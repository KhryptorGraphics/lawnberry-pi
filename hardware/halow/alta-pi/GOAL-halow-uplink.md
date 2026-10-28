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
| E | Each direction reaches the model's rate for the rate it carried | `iperf3 -w 256K -t 40` both directions, same tool, same window; identify the carrier **by definition** (the row whose `total_sent` moves fastest during traffic) and read **that row's** model average from `mmrc_table` | **each direction ≥ 85 % of the model's average for the rate actually carried** — not merely symmetric. Model averages: 4 MHz SGI MCS2 **4.32**, 4 MHz LGI MCS2 **4.03**, 4 MHz SGI MCS3 **5.56**, 4 MHz LGI MCS3 **4.72** Mbit/s |
| F | Frames not lost on the carried rate | the carrier row's retry gap (`total_sent` vs `total_success`, fields 13/12) and its `back_mpdu_failure` (field 15), sampled **during traffic** on the row identified by definition | **≈ 0 %** on the carried rate. Measured today: MCS2 SGI 4.5 % / 0 MPDU failures, MCS3 ~20–22 % / MPDU failures recorded |
| G | Every change attributable | each change has one named cause, one measurement, one commit | no bundled changes |

**F and E are the two that were still open when this goal was written.** D and C are the
storm, which is a defect regardless of its effect on throughput. A and B are
preconditions — without them nothing else can be measured.

**Symmetry is not health.** A pre-port boot measured 3.09 Mbit/s up against
3.28 down — 94 % — and both directions sat at only ~55-58 % of the 5.66 Mbit/s
the board's own `mmrc_table` gives 4 MHz SGI MCS3, while the historical
5.67 Mbit/s downlink was ~100 % of it. A link that is uniformly degraded
satisfies a symmetry test, so E is an **absolute** target against the model,
re-read from `mmrc_abridged_table` at measurement time.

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
- **The chip-BUSY backport HAS NOW RUN, and it changed nothing measurable.**
  Measured on boot `f74ca13f` (2026-10-28), the module loaded (`srcversion 44F8DA60`),
  and the wait path was genuinely exercised: over a 40 s upload the chip-BUSY
  **delta** was `waits = 9,317`, `polls = 9,319`, **`timeouts = 0`**, and in every
  later reading `polls == waits` **exactly** (65,091 / 90,037 / 108,670) — so the
  chip released MISO on the **first** 8-byte burst, every time. The protocol
  violation was **real and the backport fixes it**, at ~0.1 % of the write path.
  The A/B showed **no throughput effect in either direction**: the sign is
  unstable across runs and the magnitude sits inside the link's own
  2.67–3.11 Mbit/s spread. **Keep it (correct and cheap); do not spend another
  cycle on it.**
- **The storm is unchanged by the backport**: still ~16,500/s at idle with
  `gpio-567` idling `lo`, exactly as pre-port. A wait that only runs on CMD53 writes
  cannot sustain an idle storm. **The storm's mechanism is still open** — the
  remaining suspects are the card-status path and the GPIOA_9 bias.
- **The board is reachable again** (SSH over the IPv6 link-local path; IPv4 lease
  `192.168.1.184` restored). The measure script on the board was re-pushed and
  hash-verified at `6957fa3e…`.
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

## Current state, as of the end of 2026-10-28 (23:40)

**The board is UP and the backport has been measured.** It was power-cycled at the
bench and came back on a new boot id (`f74ca13f-58f2-4a0b-af2f-c4061f2864bd`) with
the backport **loaded** (running `srcversion` = installed `srcversion` =
`44F8DA607456487060B8478`, all five `spi_chip_busy_*` parameters present). The
measure script on the board was **re-pushed and hash-verified at `6957fa3e…`**, so
the repo and the board are in sync. SSH works over the IPv6 link-local path; the
IPv4 lease `192.168.1.184` is back.

**Do not power-cycle the board.** It is working, and the live session's state would
be lost. **Do not re-run the busy-poll cycle** — it is settled.

**The headline finding: frame loss that belongs to the RATE, not the link.**
Two rows measured in a **single snapshot during traffic**:

| Row | MCS / BW / Guard | `Evidence` | `Average` | retry gap | MPDU success/fail |
|---|---|---|---|---|---|
| **idx 17** (carrier this window) | MCS2 4 MHz SGI | 100 | 96 | 69,257 − 66,134 = **4.5 %** | 13 / **0** |
| idx 23 (idle this window) | MCS3 4 MHz SGI | 0 | 0 | 264,476 − 211,619 = **19.9 %** (cumulative) | 0 / **1** |

and an earlier snapshot of idx 22 (MCS3 4 MHz **LGI**) read
42,540 / 53,911 = **21.1 %** retry gap with `back_mpdu_success` 21 /
`back_mpdu_failure` 6 = **22.2 %** of MPDUs failed.

**So MCS2 loses ~3–4.5 % of attempts and records no MPDU failures, while MCS3
loses ~20–22 % and does record them.** The loss belongs to the **rate**. The
MPDU-level counters **are** populated — an earlier reading that showed them at 0
was taken on rows that were not carrying traffic.

**On the carrier the controller's view matches reality**: `Average = 96` against
an observed 95.5 %. So "the controller picks a rate it cannot sustain" is
**not** established — on MCS2 it is satisfied. What is established is that the
**MCS3 rows lose ~1 frame in 5**, and that the controller reaches for MCS3
often enough to put the traffic there (it did so in earlier windows, on idx 22
and 23). Whether that is a stale-evidence problem or the MCS3 failures being
invisible to the controller is **still open**.

For context only, **not** as a measurement of today's link: the AP historically
reported `RX MPDUs with FCS fail` at ~14 %. That counter's reading command is
**not recorded anywhere in this repo** and the name exists in neither current
driver build, so it cannot be re-read on this pair — see the README's caveat.

**The carried rate moves between windows.** The `A`/`B`/`L` selection markers are
not a stable selector, and the traffic appeared on index 22 (MCS3 4 MHz LGI), index
23 (MCS3 4 MHz SGI) and index 16/17 (MCS2 LGI/SGI) at different times, with the
guard interval switching mid-session. **Find the carrier by definition — the row
whose `total_sent` increments fastest during traffic — and annotate every throughput
number with the carried row and its model average.** Today's 2.67–3.11 Mbit/s is
**62–72 % of the MCS2 SGI model average (4.32 Mbit/s)**.

---

## Order of work

### 0. Confirm the state; do not disturb the board

```sh
cat /sys/module/morse/srcversion   # 44F8DA60 = the built backport is running
```

**Do not power-cycle** and **do not re-run the busy-poll A/B** — both are settled.
Do not `rmmod`/`modprobe` the radio under any circumstances.

### 1. Characterise the loss and the oscillation — this is now the main task

The loss belongs to the **rate**: MCS2 loses ~3–4.5 % of attempts with no MPDU
failures; MCS3 loses ~20–22 % and does record them. And the carrier
**oscillates** between the two, with the guard interval switching too. If the
MCS3 loss is what drives the oscillation, the oscillation *is* the run-to-run
throughput spread (2.67–3.11 Mbit/s on a fixed configuration) — a spread wider
than any effect being chased.

Measure it, per rate row, **during traffic**:

```sh
sudo -n cat /sys/kernel/debug/ieee80211/phy1/morse/mmrc_abridged_table
```

Snapshot the table, run a 35 s upload, snapshot again, and report the row whose
`total_sent` moved most, with its `Evidence`, `Average`, `Retry`, `total_success`,
`total_sent`, `back_mpdu_success` and `back_mpdu_failure`. **Column semantics
are settled in the README** (fields 7/8 = Evidence/Average, 12/13 =
total_success/total_sent, 14/15 = MPDU success/fail) — read them from
`mmrc_debugfs.c`'s `seq_printf` order, not by eye.

Do this **repeatedly over several minutes**, recording which row carries each
time. The question to answer is: **does the controller move off MCS3 because
it observes the MCS3 loss, and does the MCS3 loss correlate with the
throughput dips?** On MCS2 the controller's view is accurate
(`Average = 96` vs an observed 95.5 %), so the MCS3 behaviour is the anomaly.

### 2. Test whether the MCS3 loss is in the air or in the card

The driver records MPDU failures on the MCS3 rows, so the loss is **visible to
the driver**, not something that happens after its accounting. That narrows the
suspects to the transmit path: the **one-skb-per-page TX handoff** (the station
pushes only ~250 TX pages/s), the DMA tail, or the chip's card-status path.

Correlate on the Alta alone:
- `Data Tx` pages/s and the page-write counters from `page_stats`
- `spi_transfer_start`/`stop` medians (the README records 893 µs at 1205 B and
  400 µs at 522 B)
- the carrier row's retry gap over the same window

### 3. Attack the storm separately

The storm is idle-driven and unchanged by the backport: ~16,500/s at idle with
`gpio-567` idling `lo`, where the AP idles `hi`. The card's status registers all
read 0 (`INT1_STS`, `INT2_STS`, `TRGR1_STS`, `TRGR2_STS`) while the line is
asserted. The remaining candidates are the **card-status path** (the unserviced
`BIC|ECSI` source) and the **GPIOA_9 bias** — the `halow-hc01p.dts` pull-up
group, now the next lever since the backport is spent. `spi_reg_read_lost` and
`_recovered` are both 0, so the status reads succeed while returning 0: the
fault is electrical or in the card's status path, not in a failing register read.

### 4. Choose the next lever from what the counters say

| Observation | Reading | Next lever |
|---|---|---|
| Retry gap high on MCS3, low on MCS2 | the controller is above the link's real capacity | **pin or bias the rate controller** — investigate `fixed_rate` / `enable_fixed_rate`, and why `Average` reads 83 when the truth is 78.9 |
| Frame loss constant across rates | it is the TX handoff, not the rate | **one-skb-per-page TX path**, then queue tunables |
| Frame loss tracks the guard interval | the LGI/SGI switch is the trigger | fix the guard-interval oscillation |
| Downlink regressed vs 5.67 with everything else fixed | a recent change or degradation | bisect recent driver/config changes, **not** the SPI clock |

Apply **one** change per cycle. The whole point of this plan was keeping each effect
attributable; bundling changes destroys that.

### 5. Record everything, in the README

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
  (`build` then `measure <AP_IP>`); the board's copy is hash-verified in sync with the
  repo at `6957fa3e…`.
- `hardware/halow/alta-pi/morse-spi.c` — the SPI transport; the chip-BUSY wait lives in
  `morse_spi_wait_chip_ready()` and is read per CMD53 write at the call site.
- `hardware/halow/alta-pi/morse-debug.conf` — module options; the busy-poll parameters
  are here and are on at boot unless explicitly set to 0.
- `hardware/halow/alta-pi/halow-hc01p.dts` — the overlay; `GPIOA_9` is the pull-up
  candidate, held back.

<!-- END GOAL PROMPT -->
