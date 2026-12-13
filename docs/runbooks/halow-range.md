# HaLow range test: the Pi 5 and the Alta to the Orange Pi access point

Measures how far each mower radio can be from the access point and still meet the link
acceptance of GOAL step 5.3: **at least 500 kbit/s UDP both ways, a 10 Hz ping with 0 % loss and
an RTT under 500 ms at 300-400 m**, with no wedge and no reassociation
([`GOAL-halow-stable-mow-link.md`](../../hardware/halow/alta-pi/GOAL-halow-stable-mow-link.md), steps A4 to A6).

**No range has been measured.** [`distance-sweep.csv`](../../hardware/halow/alta-pi/distance-sweep.csv)
holds three rows, all at 0 m, all taken against the retired Pi Zero access point. Every row below is
blank until somebody fills it.

**What it touches.** The HaLow radio of the station under test (`halow0` on the Pi 5; the Alta's
HaLow interface) and the access point's radio and bridge on the Orange Pi 4 Pro. The mower
stays off: nothing here drives or commands an actuator. It changes no configuration; the only
state it stops is the stations' link-watch timer, which the last step restores.

## Read this first: the topology changed under the test plan

The GOAL file's Track A was written for **AP1**, a Pi Zero 2 W (`giggahalow`, `10.41.254.1`,
interface `wlh0`, control socket `/var/run/hostapd_s1g`). That access point is retired. Today
([`docs/halow-topology.md`](../halow-topology.md)) the access point is the Orange Pi 4 Pro,
`192.168.1.36`: `hostapd_s1g`, SSID `orangepi4pro-halow0`, S1G operating class 71, channel 28,
SAE; the Pi 5 and the Alta are both stations, each holding a house-LAN lease over the radio, and
both also have Wi-Fi to the same LAN with a **lower route metric**.

Two consequences shape every step below:

- **A route or an address proves nothing about the radio.** `ip route get 192.168.1.36` answers
  `dev wlan0` on a healthy radio. Only a probe **bound to the HaLow interface**
  (`ping -I halow0 ...`) can have crossed it, and a throughput number is believed only after the
  byte counter of `halow0` moved by about the payload.
- **The sweep harness cannot be run unchanged.**
  [`halow-distance-sweep.sh`](../../hardware/halow/alta-pi/halow-distance-sweep.sh) hard-codes AP1:
  `AP_HA=10.41.254.1`, `wlh0` and `/var/run/hostapd_s1g`. This page gives the same readings with the
  Orange Pi's names, and keeps the harness's CSV columns so results line up with the old rows.

## Rules from the GOAL file that apply here

1. **One change per cycle.** Never move the antenna, change a channel or width and run the sweep in
   one window.
2. **Same-boot baseline** before the sweep (distance under 5 m, same room, same boot). Cold-boot
   versus warm-boot comparisons are invalid.
3. **Record the carrier row with every throughput number**, found by the counter that moved, never
   by the idle `A` marker.
4. **Never fabricate.** A counter that cannot be read is written `unavailable` with the paths that
   were searched; it is not a zero.
5. **Label tool, direction and binding.** iperf3 and iperf2 are not comparable; uplink and downlink
   are separate rows; UDP tests use `-u` (without it `-b 500K` is rate-limited TCP).
6. **A wedged radio is cleared by a physical power cycle at the bench only.** No `rmmod`, no
   watchdog, no GPIO toggle (an unbind caused a kernel Oops on 2026-10-27).
7. **Verify association on the AP side** with `all_sta` and `station dump`, not `iw dev halow0
   link`, which prints "Not connected" on an access point whatever is associated.
8. **Automatic recovery is off during the test.** The stations' link-watch timer restarts
   `wpa_supplicant` after 3 minutes and reboots after 10; it would mask the dropout the test exists
   to catch.
9. **The regulatory cap is not negotiable.** EIRP must stay at or below 36 dBm; with a 12 dBi
   antenna that is 24 dBm of transmit power. The Orange Pi's netpanel computes its own cap as
   `min(30, 36 - ANTENNA_GAIN_DBI)` with the gain constant in
   [`panels/netpanel/netpanel/ap.py`](../../panels/netpanel/netpanel/ap.py), and the installed driver
   options cap the card at 20 dBm
   ([`hardware/halow/orange-pi/README.md`](../../hardware/halow/orange-pi/README.md)). Read the
   **actual** transmit power back before every test day and write it in the sheet; do not assume it.

## Before the test (hardware gate, GOAL step A0)

Do not transmit with an unconfirmed radio setup. Confirm and record all four:

1. **Band.** Antennas rated for 902-928 MHz with the gain stated at 915 MHz.
2. **Connector** on each end (the Orange Pi's HaLow HAT, the Seeed WM6108 on the Pi 5, the Alta's
   card), with the right pigtails.
3. **Pattern: omnidirectional.** The mower moves; a directional antenna fails the stability criterion.
4. **Transmit authorisation.** The operator states the licence that applies to this radio, this
   antenna gain and this site. If any fact is unconfirmed, do not transmit.

Record privately: antenna models, gain, height above ground, mounting position on the mower (the
lid ports and posts of [`hardware/mounts/README.md`](../../hardware/mounts/README.md) when fitted),
and the AP antenna's height and position. **Never commit a coordinate.**

## Set up

On **each station** under test (`ssh kp@192.168.1.60` for the Pi 5, `ssh ubuntu@192.168.1.63` for
the Alta, see [`bench-bring-up.md`](bench-bring-up.md)):

```bash
systemctl list-timers 'halow-*'                         # is halow-link-watch.timer there?
sudo systemctl stop halow-link-watch.timer halow-link-watch.service   # only if it was listed; note the time
iw dev                                                  # the HaLow interface name (halow0 on 2026-12-07)
cat /etc/default/halow-routing 2>/dev/null              # HALOW_IF, HALOW_TABLE: the source rule's table
ip -4 -o addr show dev halow0                           # the lease: this address is the client's -B
ip -4 rule show | grep lookup                           # the from-lease rule that sends it out of halow0
sudo /apps/lawnberry-pi/scripts/halow_station_check.sh   # PASS/FAIL per reconnect setting (Pi 5; copy it to the Alta)
```

[`scripts/halow_station_check.sh`](../../scripts/halow_station_check.sh) prints one PASS or FAIL per
station setting and exits 1 on any FAIL. Its `scan_freq` default (`HALOW_SCAN_FREQ`, 5520) is the
retired AP1's channel as the stations saw it, so a failing `scan_freq` line may be that stale
default and not a fault; read the line before deciding, and record it either way.
The Alta has no `/etc/default/halow-routing` (checked 2026-12-13): its `halow-watchdog` keeps the
source rule, and [`halow-routing.alta`](../../hardware/halow/alta-pi/halow-routing.alta) is only
the record of its values (`halow0`, peer `192.168.1.16`). Read the interface name from `iw dev`.

On the **backend** of the Pi 5, confirm the monitor is only observing and see its view:

```bash
curl -s http://127.0.0.1:8081/api/v2/halow/link     # state, associated, ssid, bssid, on_expected_ap, rtt_ms
grep -E 'HALOW_(PEER_ADDR|EXPECTED_SSID|ENABLE_RECOVERY)' /apps/lawnberry-pi/.env   # recovery is 0 or unset
```

`recovery_mode` in that reply must be `observe`. `POST /api/v2/halow/link/check` runs one check at
once and never recovers anything (the dashboard's **Check now** on `/controllers` calls it).

On the **access point** (`ssh kp@192.168.1.36`), once, to know what you are measuring:

```bash
sudo /usr/local/sbin/hostapd_cli_s1g -p /run/netpanel/hostapd -i halow0 status
sudo /usr/local/sbin/hostapd_cli_s1g -p /run/netpanel/hostapd -i halow0 all_sta   # one block per station: its MAC, flags [AUTH][ASSOC][AUTHORIZED], signal
sudo /usr/local/bin/morse_cli -i halow0 channel          # Operating Frequency / Operating BW / Primary BW / Primary Channel Index
iw dev halow0 station dump                               # tx retries, tx failed per station
ls /sys/kernel/debug/ieee80211/*/morse/mmrc_table_csv    # where the rate-controller table is this boot
```

These are the commands the Orange Pi's own panel runs ([`docs/netpanel.md`](../netpanel.md);
the source is [`panels/netpanel/netpanel/halow.py`](../../panels/netpanel/netpanel/halow.py)), and its
HaLow page on `:1337` shows the same readings live while you walk. That driver reports placeholder
5 GHz numbers through `iw` (signal 0, a 650 Mbit/s rate): ignore every `iw` signal or rate figure;
the signal that means something is the one in `all_sta`.

If `mmrc_table_csv` cannot be found, write "`mmrc_table_csv` unavailable; searched
`/sys/kernel/debug/ieee80211/*/morse/mmrc_table_csv`" and leave the carrier columns `unavailable`.

Then install `iperf3` on the AP and the station if it is missing (record its version; iperf3 and
iperf2 are not comparable) and start the server on the AP:

```bash
iperf3 -s -D -p 5201            # on the Orange Pi; stop it at the end: pkill -f 'iperf3 -s'
```

## One measurement point

Do this at each distance, for **one station at a time** with the other station idle (the
channel is shared; if both must run, say so in the notes).

1. **Settle 60 s** at the point. Record the distance **and how it was measured** (tape or laser, or
   the rover's RTK fix against the AP antenna's surveyed position:
   `curl -s http://127.0.0.1:8081/api/v2/sensors/gps/rtk/diagnostics`).
2. **Association and signal, on the AP:** `all_sta` for this station's MAC (flags `[ASSOC]`,
   `[AUTH]`, the `signal` value; 0 means the driver has no reading and is recorded as `n/a`),
   `station dump` retries and failures, `morse_cli -i halow0 channel` (bandwidth and primary
   index). Read the channel at **every** point; if the operating bandwidth changed since the
   baseline, stop and write it down.
3. **Carrier row.** Copy `mmrc_table_csv` before and after the transfers. The file has one rate
   table per station: use only the rows whose column 19 is this station's HaLow MAC, and the
   carrier is the row whose `total_attempts` (column 16) grew most between the copies; its
   `total_success` is column 15, its `max_throughput` column 9 and its index column 7.
4. **Uplink, 30 s** (station sends), **downlink, 30 s** (AP sends, `-R`), UDP, **bound to the
   station's HaLow lease** so the source rule sends it out of `halow0`:

   ```bash
   LEASE=$(ip -4 -o addr show dev halow0 | awk '{print $4}' | cut -d/ -f1)
   ip -s link show halow0 > /tmp/h0-before.txt
   iperf3 -c 192.168.1.36 -B "$LEASE" -u -b 500K -l 1200 -t 30        # uplink
   iperf3 -c 192.168.1.36 -B "$LEASE" -u -b 500K -l 1200 -t 30 -R     # downlink
   ip -s link show halow0 > /tmp/h0-after.txt
   ```

   The **`halow0` byte counters must have moved by about the payload** (compare the two files);
   if they did not, the traffic left by Wi-Fi and the row is void. Write the tool, version,
   direction, target rate, window and binding in the row.
5. **Ping, 10 Hz for 60 s, bound to the radio:** `ping -I halow0 -i 0.1 -c 600 192.168.1.36`.
   Record packets received, loss in per cent, RTT average and **maximum**.
6. **Backend view** at the same moment: `curl -s http://127.0.0.1:8081/api/v2/halow/link`
   (`state`, `associated`, `bssid`, `rtt_ms`). It must agree with the above; a disagreement is
   itself a result.

## The sweep

**Baseline (under 5 m, same room), same boot.** One point as above. It must show the station
associated to `orangepi4pro-halow0` and bandwidth recorded. A baseline that is already below the
target is the finding; stop there.

**Distance sweep.** 50, 100, 200, 300 and 400 m from the access point, in that order, each point as
above. Zero disconnections and zero wedges at every point; the bandwidth readback the same at every
point (or the count of times it changed written down).

**Soak at 300 m (GOAL step A5).** Five minutes of continuous bidirectional UDP plus a concurrent
10 Hz ping, with the stations' link-watch timer still stopped:

```bash
LEASE=$(ip -4 -o addr show dev halow0 | awk '{print $4}' | cut -d/ -f1)
iperf3 -c 192.168.1.36 -B "$LEASE" -u -b 500K -l 1200 -t 300 --bidir &
ping -I halow0 -i 0.1 -c 3000 192.168.1.36
```

Watch the access point meanwhile: `all_sta` must keep listing the station, and `mmrc_table_csv`
keeps moving.

**Decision gate (GOAL step A6).** At 300-400 m: UDP at least 500 kbit/s in **both** directions,
ping loss 0 %, RTT maximum under 500 ms, no wedge, no reassociation. **Pass** is the gate for the
second pair of antennas for the Alta; **fail** is written with the limiting factor (signal floor,
MCS collapse, a wedge, interference) before anything is changed, and the next cycle changes one
thing.

## The record sheet

One line per station per distance. The columns are the harness's, so results can be appended to the
old file's header unchanged
([`distance-sweep.csv`](../../hardware/halow/alta-pi/distance-sweep.csv)); `unavailable` means the
reading could not be taken and is never a zero.

| Distance (m, method) | Station | Date / time (UTC) | TX power readback (dBm) | Operating BW / primary / freq | Associated / authenticated | AP signal (dBm) | Inactive (ms) | Stations on the AP | tx retries / failed | `halow0` bytes moved | Uplink UDP (kbit/s) | Downlink UDP (kbit/s) | Ping received / loss % | RTT avg / max (ms) | Carrier index / max / attempts / successes / ratio | Backend `state` / `rtt_ms` | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| under 5 (baseline) | | | | | | | | | | | | | | | | | |
| 50 | | | | | | | | | | | | | | | | | |
| 100 | | | | | | | | | | | | | | | | | |
| 200 | | | | | | | | | | | | | | | | | |
| 300 | | | | | | | | | | | | | | | | | |
| 300, 5 min soak | | | | | | | | | | | | | | | | | |
| 400 | | | | | | | | | | | | | | | | | |

| Gate | Threshold | Measured | Pass |
|---|---|---|---|
| UDP uplink at 300-400 m | at least 500 kbit/s | | |
| UDP downlink at 300-400 m | at least 500 kbit/s | | |
| Ping loss at 10 Hz | 0 % | | |
| RTT maximum | under 500 ms | | |
| Disconnections, reassociations, wedges | none | | |

File the raw captures (`all_sta`, `station dump`, the two `mmrc_table_csv` copies, the iperf3
output, the ping output, the byte-counter files) under
`verification_artifacts/`, one directory per point, and append the measured values, never an
estimate, to [`plan/2026-12-04-completion/RESULTS.md`](../../plan/2026-12-04-completion/RESULTS.md).
Do not file coordinates, the SAE passphrase or any key.

## If the radio wedges

Stop. Do not reload the driver or toggle a GPIO. Power-cycle the board at the bench, note the
time, the last point and what the radio's last readings were, and start the point again from the
baseline of that boot. The recovery ladder of the stations' link-watch units is for the shed, not
for a test: see [`recovery.md`](recovery.md).

## Undo

```bash
sudo systemctl start halow-link-watch.timer          # only on a station where you stopped it; note the time
pkill -f 'iperf3 -s'                                 # on the Orange Pi
```

Nothing else was changed: no channel, power or width setting, no configuration file. If you changed
a transmit power or a bandwidth for a labelled cycle, put it back and read it back before leaving.
