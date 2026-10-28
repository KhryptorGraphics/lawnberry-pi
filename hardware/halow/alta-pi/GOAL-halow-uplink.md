# GOAL — Libre Alta HaLow uplink: a correct configuration performing as expected

**How to use this file.** Paste everything between the `BEGIN GOAL PROMPT` and
`END GOAL PROMPT` markers into a fresh session as the task. It is written to be
self-contained: it states the target, the facts that are already established, the rules
that exist because something was already tried and broke, and the order in which to
proceed. The durable source of truth for the evidence is
`hardware/halow/alta-pi/README.md`; quote it rather than re-deriving.

---

<!-- BEGIN GOAL PROMPT -->

## The goal, stated so it can be checked

**Deliver a Libre Alta (Heltec HT-HC01P / MM6108) whose HaLow link is correctly
configured and performs as expected: the station associates reliably, the link is not
saturated by its own interrupt traffic, the uplink is no longer materially slower than
the downlink on the same link, and the AP's received frames are not being corrupted in
flight.**

The end state is **not** "the number went up". It is a configuration whose behaviour
matches the driver's own model of the hardware, established by measurement rather than
by inference, with every change attributable to a named cause.

### Measurable acceptance criteria

| # | Criterion | How it is checked | Target |
|---|---|---|---|
| A | Station associates | `iw dev wlan0 link` → `Connected to a8:dd:9f:4d:c6:17`; `ping -c3 -W3 <ap>` succeeds | succeeds, repeatably, across a cold cycle |
| B | Boot is healthy | `journalctl -k -b -o short-monotonic \| grep -E 'dm_read failed\|reg32_write failed'` filtered to the first 60 s | **0 failures** |
| C | No interrupt storm | Morse SPI IRQ rate, `/proc/interrupts`, two samples 10 s apart | **tens per second**, not ~16,600/s. The AP's idle rate with the same driver is ~36/s |
| D | Interrupt line idle level | `cat /sys/kernel/debug/gpio \| grep 567` | **`hi`** (the AP's idles high; the Alta's idles `lo`) |
| E | Uplink ≥ downlink | `iperf3 -w 256K -t 40` both directions, same tool, same window | uplink **≥ 90 %** of downlink on the same 4 MHz link |
| F | Frames not corrupted in flight | AP-side received-frame error counters over a measured window | **≈ 0 %** |
| G | Every change attributable | each change has one named cause, one measurement, one commit | no bundled changes |

**F and E are the two that were still open when this goal was written.** D and C are the
storm, which is a defect regardless of its effect on throughput. A and B are
preconditions — without them nothing else can be measured.

**A null result counts as success** if it is decisive. "The storm is gone and the
uplink did not move" is a real answer: it removes the storm from the causal chain and
promotes the next suspect. It must be recorded as such, not treated as failure and not
quietly retried with two changes at once.

---

## Established facts — do not re-derive these

Quoted from `hardware/halow/alta-pi/README.md`, which carries the evidence.

- **The radio is not the ceiling.** 802.11ah at 4 MHz, one spatial stream: MCS7 is
  13.0 Mbit/s PHY. The board's own `mmrc_table` models 4 MHz SGI MCS3 at max
  8.52 / avg 5.66 Mbit/s. The historical 5.67 Mbit/s downlink is *already at the
  model's average for the rate it selects*, so **the downlink is near-optimal** and the
  uplink (~2.8 Mbit/s, roughly half of that) is the outlier.
- **The AP cannot be moved to 8 MHz.** It reports `Operating BW: 4 MHz` with
  `Primary BW: 2 MHz`. The chip accepts 8 MHz (`morse_cli -i wlh0 channel -o 8`), but
  `hostapd_s1g` re-derives the channelization scheme on restart and `s1g_bw=8` is not
  an accepted key in this build. **Out of scope — a vendor-side change, not a config
  edit.** Do not attempt it.
- **The SDIO-interrupt hypothesis is RETRACTED.** An earlier conclusion that the storm
  came from `morse-spi.c` enabling an unserviced SDIO interrupt
  (`SDIO_CCCR_IEN_IENM|IEN1` / `BIC|ECSI`) was withdrawn: the AP's `mm6108_sdio` build
  does not storm (~36/s) while sharing that interrupt-enable configuration, so the
  enable is not the cause. **Do not re-apply that change as if it were new.**
- **The storm is idle-driven, not traffic-driven.** The Morse IRQ runs ~16,600/s at
  **idle** and falls to ~2,886/s under a saturated upload — the opposite of what a
  write-path stall produces. At idle there are no CMD53 writes for a busy state to
  persist from. **So the chip-BUSY backport cannot be the storm's mechanism**, and a
  null storm result from it is the *expected* outcome, not a surprise.
- **The chip-BUSY backport is already built, installed and unmeasured.** It is on the
  board's disk (`morse.ko` srcversion `44F8DA60`, all five `spi_chip_busy_*`
  parameters), the busy-poll options are in the active `morse-debug.conf`, and the
  pre-port modules are backed up on the board. It has never run.
- **`spi_reg_read_lost = 0` and `spi_reg_read_recovered = 0`**, so the status reads are
  *succeeding while returning 0* — the line is asserted with no pending chip status.
  The fault is on the board or in the card's card-status path, not in a failing
  register read.
- **The chip's own status registers all read 0** (`INT1_STS`, `INT2_STS`, `TRGR1_STS`,
  `TRGR2_STS`) while SPI_INT idles LOW; the AP's identical code idles HIGH.
- **The uplink payload is corrupted on the Alta's transmit path.** The AP sees ~15 % of
  uplink frames FCS-failed with an intact preamble, while the Alta's own
  `Invalid checksum` and `RX invalid byte count` are 0.
- **The station pushes only ~250 TX pages/s, one skb per page** — the leading
  structural suspect for the uplink ceiling.
- **The SPI clock is NOT the explanation for the downlink regression.** The 5.67 Mbit/s
  historical downlink was taken on this same board at `spi_clock_speed=16000000` with
  23 % bus duty. The clock carried 5.67, so a later 3.28 Mbit/s downlink is a
  **regression on unchanged hardware** — a recent change or degradation, not the clock.
  Name the clock only after a matched measurement separates it from the regression.
- **The AP-side FCS counter names are not reproducible on this pair.** `RX MPDUs with
  FCS fail` and `RX signal field error` exist in neither the current AP nor Alta
  driver build, and no command reading them is recorded in the repo. The README
  documents every path searched. Until the source is identified, treat the 14.2 %
  figure as a **historical reference, not a live control**, and do not report an FCS
  percentage for a new boot unless the reading command is recorded with it.

---

## Rules — each exists because something was already tried and broke

**Never `rmmod morse`, never `modprobe morse`, never unbind/rebind `spi1.0` under
`morse_spi`.** A live reload wedges the card and can leave the host unreachable. A
live reload is *not* a cold cycle: it reloads the module over the live card. The
sanctioned reset is a **physical power cycle**.

**Never reset through `/dev/watchdog`.** Tried on 2026-10-28 as a way to get the cold
cycle remotely; the board went unreachable and the AP's station entry kept its original
association stamp, so the reset was never even confirmed. `status` read `0x8000`
(`WDIOF_KEEPALIVEPING` alone — the ACTIVE bit clear, `WDIOF_MAGICCLOSE` absent), so the
driver stopped the timer when the fd closed; and writing `1` to `timeout` was meant for
`magicclose` and was silently refused. **Read watchdog attributes back after writing
them, and check which attribute you are writing.**

**Do not force `spi_inter_block_delay_bytes`.** The MM6108 needs 40,000 ns between
blocks; at 16 MHz the driver computes that as **80 bytes**. Forcing 64 — *shorter* than
the chip's requirement — wedged the card within 85–293 s on every boot it was present,
one of them idle. Leave it at the driver default.

**Do not add a boot-time delay anywhere in the SPI path.** `spi_pre_xfer_delay_us`
50/200, `spi_inter_block_delay_bytes` 128, `spi_post_write_status_bytes` 16 — every
attempt broke firmware upload at init. `spi_pre_xfer_delay_us` **must be 0 at boot**.

**Do not enable `spi_use_edge_irq=1`.** The line idles LOW; edge-triggering it would
deliver one interrupt and then never fire again, which deafens the radio and is
indistinguishable from a dead link.

**Keep `morse-debug.conf` at `spi_clock_speed=16000000`.** `install.sh` reinstalls it,
so any change ships to every future install.

**Do not modify the AP's hostapd configuration.** Out of scope.

**`halow-link-watch` cannot be pointed at this board.** Its unit requires
`/sys/class/net/halow0` and its default interface is `halow0`, while this board's
radio is `wlan0` — so it cannot run here, by construction. Do not set
`HALOW_WATCH_IFACE=wlan0` for it, or it gains the reboot path it currently lacks.

---

## Current state, as of the end of 2026-10-28

**The board is wedged and unreachable.** The AP's station counters are frozen (rx
101,538,060 / tx 26,690,035) with `inactive time` climbing, `signal -9 dBm`, no ping,
and both the IPv6 link-local and IPv4 SSH paths dead. There is **no remote reset
path**: the Alta's only route in is the HaLow link through the AP, and the reset GPIO
(`gpio 50`) needs the `spi1.0` unbind that caused a kernel Oops on 2026-10-27.

**The backport survives the outage** — it is installed on disk and the power cycle
loads it. **The board's copy of the measure script is stale** (`a7e5c3fe…`) versus the
repo's (`6957fa3e…`); it must be re-pushed before measuring. The re-push commands and
the expected sha are in the README's "State of the board" section.

---

## Order of work

### 0. Recover the board — physical, with console access

Cold power cycle at the bench. Then, **before anything else**:

```sh
cat /sys/class/watchdog/watchdog0/bootstatus   # settles whether the watchdog fired
cat /sys/module/morse/srcversion                # must be 44F8DA60 (the built backport)
cat /proc/sys/kernel/random/boot_id            # must differ from edadfdb4-…
```

`srcversion` must read `44F8DA60`. If it reads `F6FAF26B`, the new module did not
load and **nothing measured afterwards is a measurement of the backport**.

**Be at the board with console access.** The next boot runs the busy poll for the first
time during firmware upload — the phase where every prior timing change broke init. If
it wedges there, only the console recovers it. The README gives a `sed` line to boot
once with `spi_chip_busy_poll_bytes=0` and enable it at runtime instead.

If the board returns on its own, treat that boot as a **warm reset**, not the sanctioned
cold cycle; its numbers are not comparable to a clean cold boot and must be labelled.

### 1. Establish the pre-port baseline on this boot

Run the measure half with the poll **off** — this is the control:

```sh
echo 0 | sudo tee /sys/module/morse/parameters/spi_chip_busy_poll_bytes
sudo sh /home/ubuntu/halow/halow-busy-poll-apply.sh measure 192.168.1.235
```

Check the AP's iperf3 server is listening on 5201 first (`ssh root@192.168.1.235
'pgrep -af iperf3; netstat -ltn | grep 5201'`) — it was started by hand and does not
survive an AP reboot.

Record: boot-health gate, failed-CMD53 count, chip-BUSY counters, IRQ rate, uplink and
downlink, carried rate. **This is the control arm.** The chip-BUSY counters there are 0
*by construction* and carry no information — read the throughput and the IRQ rate.

### 2. Run the backport

```sh
echo 8 | sudo tee /sys/module/morse/parameters/spi_chip_busy_poll_bytes
sudo sh /home/ubuntu/halow/halow-busy-poll-apply.sh measure 192.168.1.235
```

Same boot, same RF, same warm-up — so any difference is the backport and nothing else.
The parameter is read on every CMD53 write, so it takes effect immediately with no
reload.

**Read the chip-BUSY DELTA, not the absolute value.** The absolutes also count the
CMD53 writes of the boot-time firmware upload. The script now prints the delta and
labels the arms, so a `waits == 0` here is a *real* falsification of the busy-poll
hypothesis — distinct from the absent-counter and disabled-poll cases, which the script
reports as `UNAVAILABLE` and `CONTROL` rather than as results.

### 3. Choose the next lever from what the counters say

| Observation | Reading | Next lever |
|---|---|---|
| Storm gone (IRQ → tens/s), uplink unchanged | the storm was not the uplink's cause | **one-skb-per-page TX path** — the station pushes ~250 pages/s, one skb per page |
| Storm persists (IRQ still ~16,600/s) | the storm has another source | **card-status path / GPIOA_9 bias** — the `halow-hc01p.dts` pull-up group, held back until now |
| Uplink still below downlink with no storm | the TX handoff is the ceiling | the TX page handoff, then queue tunables |
| FCS failures persist | payload corruption is independent | the transmit path's DMA/handoff |
| Downlink regressed vs 5.67 with everything else fixed | a recent change or degradation | bisect recent driver/config changes, **not** the SPI clock |

Apply **one** change per cycle. The whole point of this plan was keeping each effect
attributable; bundling changes destroys that.

### 4. Record everything, in the README

For each cycle: the boot-health gate, the IRQ rate before and after, the gpio idle
level, both directions with the tool and window stated (iperf3 vs iperf2 are **not**
comparable and must be labelled), the chip-BUSY counters and their delta, the AP-side
link counters with the exact command used, and the carried rate.

Add only what the measurements produce. **Do not restate the findings already in the
README** (the IEEE rate table, the expected-vs-measured comparison, the `hostapd_s1g`
key matrix, the 8 MHz blocker, the BUSY-bias observation). Add what is new.

---

## How to report

State the measurement, not the intention. If the uplink moved, give the number, the
tool, the window, and the baseline it is compared against. If it did not, say that, and
say what that rules out — a null result that removes a suspect is progress.

Never report a number the harness cannot distinguish from an artifact: an absent
counter, a disabled poll, an unreadable `srcversion`, a cold-boot measurement compared
against a soaked-boot baseline, or an FCS percentage with no recorded reading command.

**Never fabricate a command, a counter, or a result.** If a counter cannot be read,
record that it cannot be read and what was searched. The README's value is that it
records what was tried and what it cost — including the failures.

---

## Reference

- `hardware/halow/alta-pi/README.md` — the notes of record: baselines, retractions,
  the "Do not do these" list, the state of the board, and the handoff commands.
- `hardware/halow/alta-pi/halow-busy-poll-apply.sh` — the build and measure driver
  (`build` then `measure <AP_IP>`); the repo copy is authoritative, the board's is stale.
- `hardware/halow/alta-pi/morse-spi.c` — the SPI transport; the chip-BUSY wait lives in
  `morse_spi_wait_chip_ready()` and is read per CMD53 write at the call site.
- `hardware/halow/alta-pi/morse-debug.conf` — module options; the busy-poll parameters
  are here and are on at boot unless explicitly set to 0.
- `hardware/halow/alta-pi/halow-hc01p.dts` — the overlay; `GPIOA_9` is the pull-up
  candidate, held back.

<!-- END GOAL PROMPT -->
