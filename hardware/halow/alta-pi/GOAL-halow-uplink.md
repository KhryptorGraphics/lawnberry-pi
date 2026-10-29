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
configured and performs as expected:**

- the station **associates reliably** and the link stays **usable** — data
  actually flows — under sustained traffic;
- the **interrupt storm is ended** — the Morse SPI IRQ falls to tens per second
  and `gpio-567` idles `hi`, not `lo`;
- **each direction reaches the model rate for the rate it actually carries**,
  with an absolute floor of **4.5 Mbit/s** per direction;
- the **spread across ≥ 5 consecutive transfers is ≤ 10 %**;
- the **retry rate on the carried rate is reported** from the station's own
  counters — it is a diagnostic, not a pass condition;
- and the whole configuration **reproduces across a cold power cycle**.

The end state is **not** "the number went up", and **not** "the uplink matches the
downlink". Today's state — both directions at ~3.1–3.3 Mbit/s, which is
symmetric — satisfies a naive symmetry test while failing the storm, the level
and the variance criteria. **The criteria below are the test, not this
paragraph.** It is a configuration whose behaviour matches the driver's own
model of the hardware, established by measurement rather than by inference, with
every change attributable to a named cause.

### Measurable acceptance criteria

| # | Criterion | How it is checked | Target |
|---|---|---|---|
| A | Station associates **and the link is usable** | `iw dev wlan0 link` → `Connected to a8:dd:9f:4d:c6:17`; `ping -c3 -W3 <ap>` succeeds; **and a transfer completes** (`iperf3 -c <ap> -t 10` reaches its receiver line) | succeeds, repeatably, across a cold cycle. **The transfer is required**: the association survives the wedge — `connected time` kept climbing past 3,000 s while no data crossed — so association alone can pass while the link is unusable |
| B | Boot is healthy | `journalctl -k -b -o short-monotonic \| grep -E 'dm_read failed\|reg32_write failed'` filtered to the first 60 s | **0 failures** |
| C | No interrupt storm | Morse SPI IRQ rate, `/proc/interrupts`, two samples 10 s apart | **tens per second**. Measured idle **~17,400/s** (boot `b8bf5207`); traffic suppresses it to a variable **1,100–9,000/s** but never removes it — it is a **continuous spurious-interrupt loop** at ~1.00 driver read per interrupt. The AP's idle rate with the same driver is ~36/s |
| D | Interrupt line idle level | `cat /sys/kernel/debug/gpio \| grep 567` | **`hi`** (the AP's idles high; the Alta's idles `lo`) |
| E | Each direction reaches the theoretical rate for the rate it carried | `iperf3 -w 256K -t 40` both directions, same tool, same window; **identify the carrier by diffing `mmrc_table_csv`'s per-row `total_attempts`/`total_success` before and after the transfer** — it prints **all 32 rows**, so the index-keyed diff is sound. **Do NOT use the `Last Attempt` column**: it is the *last cycle's* attempt count and reads **0** in most snapshots even while traffic is flowing. **Do NOT use the abridged table for this** — it prints only the 5 *selected* rows, so a row entering or leaving that set mid-window yields impossible deltas. Read the theoretical rate from the **`max`** column of `mmrc_table` — **never the `avg` column, which is a rolling empirical average (`sum_throughput / avg_throughput_counter`) and already contains the retries and host stalls being measured** | **Two conditions, both required.** (i) each direction **≥ 4.5 Mbit/s per direction as the absolute floor**, and **≥ 85 % of the carried row's `max`** as the aspirational ceiling. **The 4.5 Mbit/s floor excludes index 16** (MCS2 LGI, `max` 4.69 → 85 % = 3.99); **index 17 (MCS2 SGI, `max` 5.85 → 85 % = 4.97) is excluded only by the aspirational ratio**, so it would pass the floor alone. **The ratio target is aspirational; the measured gate is the absolute floor.** The link's own history: downlink **5.67 Mbit/s** (AP → Alta, 30 s, 256 KiB, recorded as **MCS6–7**) and **5.49** in a 600 s soak; uplink **2.65–2.67** TCP, **3.14** UDP, and **2.67** in a 600 s soak. **The uplink's absolute range is unchanged** — 2.65–3.14 historically, 2.47–3.11 today — so **the uplink is at its historical norm and is NOT in regression**; the **downlink is** (5.67 → ~3.2) and that is the anomaly to bisect. The historical ratios are **bounded, not exact**: the uplink is **32–40 %** of an MCS3 `max` of 7.80; the historical downlink is **38–75 %** of its carried row's `max` depending on whether the carrier was index 28 (`max` 7.99) or index 47 (`max` 15.0) — **the carrier was not recorded per arm, so no single historical ratio may be quoted.** **Record the historical per-direction best as the regression baseline**: downlink **5.67**, uplink **3.16**. (ii) the carrier must be the **highest row the link supports**, not merely the row it happens to sit on. `max`, read live: 4 MHz SGI MCS3 (idx 23) **7.80**, 4 MHz LGI MCS3 (idx 22) **6.96**, 4 MHz SGI MCS2 (idx 17) **5.85**, 4 MHz LGI MCS2 (idx 16) **4.69** Mbit/s |
| F | Sustained throughput, not a single number | per-transfer Mbit/s **and its variance** across ≥ 5 back-to-back transfers, each annotated with the carried row | **≥ 85 % of the carried row's `max`**, with the **spread across transfers ≤ 10 %**. This session measured **2.19–3.08 Mbit/s across four pairing rounds — a 29 % spread** with the carrier unchanged on index 23, so the variance is as much the problem as the level. The **retry-rate counters** (retry gap, `back_mpdu_failure`) are **diagnostics**, not the target: throughput ran ~2.2–3.16 Mbit/s on MCS2 and MCS3 carriers alike. **Sustained baseline** (600 s soaks): downlink **5.49**, uplink **2.67** Mbit/s |
| G | Every change attributable | each change has one named cause, one measurement, one commit | no bundled changes |
| H | Reproducible across a cold cycle | repeat the measurement after a physical power cycle **at the bench with console access** — this is the *only* legitimate reason to power-cycle the board, and it is never done to re-measure the current configuration | the same carried row, the same throughput and the same spread, within the variance above |

**C and D are the storm, and both still fail** — the IRQ sits at **~17,400/s**
at idle (C wants tens) and `gpio-567` still idles `lo` (D wants `hi`). The
storm is a defect in its own right, and it is **also a candidate cause of the
throughput deficit**: its small reads contend for the same SPI bus the payload
path uses. **Step 2 is DONE and the split is measured** — the storm's reads occupy
**41.3 % of the window exclusively under load** (a lower bound — the tracer
captures only ~77 % of reads loaded) and ~92 % of payload transfer time has
storm reads inside it. Do not re-run that measurement.
**E, F and H are the throughput and reproducibility criteria** — the level
against the model, the variance across
transfers, and whether it survives a cold cycle. A and B are preconditions —
without them nothing else can be measured. **H never got measured at all**: no
result from this session has been shown to reproduce across a cold cycle.

**Symmetry is not health, and the deficit is shared.** A pre-port boot measured
3.09 Mbit/s up against 3.28 down — 94 % — and today's numbers are the same
shape: ~3.1–3.3 Mbit/s in **both** directions. Each is short of the model
`max` for the row it carried (32–53 %, depending on the row), so a link that
is uniformly degraded satisfies a symmetry test. **E is therefore an absolute
target** — against the model, read per measurement, with a **floor of 4.5
Mbit/s per direction** so the link cannot pass by settling on a slow row.

**A null result counts as success** if it is decisive. "The storm is gone and the
uplink did not move" is a real answer: it removes the storm from the causal chain and
promotes the next suspect. It must be recorded as such, not treated as failure and not
quietly retried with two changes at once.

---

## Established facts — do not re-derive these

Quoted from `hardware/halow/alta-pi/README.md`, which carries the evidence.

- **The radio is not the ceiling, but the deficit is SHARED.** 802.11ah at 4 MHz,
  one spatial stream: MCS7 is 13.0 Mbit/s PHY. The board's own `mmrc_table`
  gives the theoretical rates the carrier row must be read against — **read
  the `max` column live** (the columns are `BW Guard Sel MCS SS Index max avg`;
  **`max` is the theoretical rate and `avg` is a rolling EMPIRICAL average** —
  `sum_throughput / avg_throughput_counter` — so **never use `avg` as a
  denominator**): on boot `b8bf5207`, 4 MHz SGI MCS3 (idx 23) **max 7.80**,
  4 MHz LGI MCS3 (idx 22) **max 6.96**, 4 MHz SGI MCS2 (idx 17) **max 5.85**,
  4 MHz LGI MCS2 (idx 16) **max 4.69** Mbit/s. **`max` is a per-boot,
  per-row value** (index 23 read **7.32** on `f74ca13f`, **7.80** on
  `b8bf5207`) — read it live in the window being measured. **The old framing —
  "the downlink is near-optimal and the uplink is the outlier" — is
  superseded.** It compared the historical 5.67 Mbit/s downlink (measured on
  **MCS6–7**) against the **MCS3** model row, which is not like-for-like.
  Measured today, on boot `f74ca13f`, **both directions deliver ~3.1–3.3
  Mbit/s** (uplink 3.08–3.16, downlink 3.19–3.28), each on a different rate
  row — so they are equally short of their own `max`, and **a TX-path-only
  defect cannot explain a downlink that is equally degraded.** A shared-path
  cause fits, and the candidate is the **~17,400/s IRQ storm contending for
  the same SPI bus mutex the host-to-chip TX path needs**. **Step 2 is DONE**
  and the split is measured: the storm's reads take **41.3 % of the window
  exclusively under load** (a lower bound — the tracer captures ~77 % of
  reads loaded) and **~92 % of payload transfer time has storm reads inside
  it**. **But the storm's share of the throughput residual is NOT
  established** — the storm is a *confirmed robustness and CPU defect*
  (15 % of a core at idle, ~11 register reads per payload transfer), and the
  residual also contains a **~16.5 % retry rate** and the air sitting at
  **54 % occupancy**. Do not claim the storm is the throughput lever.
  Note also that the uplink has **not** changed (3.09 pre-port, 3.08–3.16
  today) while the downlink is well below its historical 5.67 — a
  downlink-side regression whose cause is unknown, and whose historical figure
  may not be comparable (different AP state, 28 vs 27 dBm, unknown carried
  row. **The iperf caveat is RESOLVED**: the AP has had **iperf3 3.22** since
  2026-10-28 06:10, so the historical 5.67/2.65 figures and this session's
  runs are **directly comparable**.)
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
- **The storm is a CONTINUOUS spurious-interrupt loop, not an idle-only
  artifact** — and the backport was not a no-op, it simply did not move the
  number. The Morse IRQ runs **~17,400/s at idle** (flat across 7 windows) and
  falls to a **variable 1,100–9,000/s band under a saturated upload**; it is
  back to ~17,400/s within ~6 s of traffic stopping. The function trace shows
  the driver does **~1.00 read per interrupt** in both states (87,804 reads /
  87,613 handler calls idle), and the chip's `INT1_STS` reads **0** — so the
  line is asserting with nothing pending behind it. **Traffic slows the storm,
  it does not remove it.** **By mechanism, not by state:** the backport
  changes the **CMD53 write** path, while the storm is **spurious-interrupt
  register reads** on a different path — so the backport cannot touch it,
  idle or loaded.
  **But the wait did engage and did fix a real protocol violation** (Δwaits
  9,317, Δtimeouts 0, the chip released MISO on the first 8-byte burst every
  time) — it simply had no throughput leverage. Do not read the storm as
  "idle-only": it is present under load at ~4,000 interrupts/s against ~18
  payload transfers/s — about 11 register reads per page moved.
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
- **The storm is unchanged by the backport**: still ~17,400/s at idle with
  `gpio-567` idling `lo`, exactly as pre-port. A wait that only runs on CMD53 writes
  cannot sustain an idle storm. **The storm's mechanism is still open** — the
  remaining suspects are the card-status path and the GPIOA_9 bias.
- **The board is DOWN again** (see "Current state"). When it was up on boot
  `f74ca13f` the measure script on it was re-pushed and hash-verified at
  `6957fa3e…`, so repo and board are in sync for the next cycle.
- **`spi_reg_read_lost = 0` and `spi_reg_read_recovered = 0`**, so the status reads are
  *succeeding while returning 0* — the line is asserted with no pending chip status.
  The fault is on the board or in the card's card-status path, not in a failing
  register read.
- **The chip's own status registers all read 0** (`INT1_STS`, `INT2_STS`, `TRGR1_STS`,
  `TRGR2_STS`) while SPI_INT idles LOW; the AP's identical code idles HIGH.
- **The retry rate is real and rate-dependent.** Measured globally over one
  30.16 s upload (all rows, `mmrc_table_csv`): **+7,732 attempts, +6,455
  successes = a 16.5 % retry rate**, and it is rate-dependent (MCS3 rows
  ~83–84 % success against MCS2 ~94–95 %). **This is a RETRY rate, not a
  loss rate**: the AP's `rx_crc_errors = 0` on every interface, so no
  *corrupt* frame reached it, and successes are within 1,277 of attempts
  rather than equal to them — the extra attempts are consistent with
  retransmissions. **But the retry rate alone does not explain the
  throughput**: 2.2–3.16 Mbit/s was seen on MCS2 and MCS3 carriers alike, so
  the carrier's retry rate and the throughput are decoupled.
- **The TX page path is RULED OUT as the ceiling** (measured 2026-10-28):
  227 pages/s at 1,360 B per page reproduces the measured 2.47 Mbit/s exactly,
  bus duty is **15.6 %**, `Queue stop` is **1.61 %** of page writes, and
  `Page write fail` is **0**. The 16 MHz clock has ~6× headroom. **Do not
  re-test the page handoff or the clock.**
- **The SPI clock is ruled out on BOTH sides.** The downlink's historical
  5.67 Mbit/s was carried on this same board at `spi_clock_speed=16000000`, and
  today's uplink runs at **15.6 % bus duty** — roughly 6× headroom — on that
  same 16 MHz clock. What remains unexplained about the downlink is that
  5.67 → ~3.28 Mbit/s drop on unchanged hardware: a recent change or
  degradation, **not** the clock — and the historical figure may not even be
  comparable (different AP state, 28 vs 27 dBm, unknown carried row).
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

**Budget the load, and run the decisive measurement first.** The board has now
wedged **twice under sustained upload** — once after ~160 s, once after ~90
minutes of near-continuous transfer. So: run the **tracepoint bus-occupancy
split first**, on a freshly cycled board, before any other experiment; keep
the transfer load light while doing it; and do not run long campaigns. A
measurement that needs a live board is worth more than another throughput
number.

**Never run overlapping transfers against the AP's single iperf3 server.**
Failures then read as `Connection reset by peer` or `the server is busy
running a test`, and look exactly like a link wedge. **One client at a time**,
and verify the server plus an ICMP ping before believing any transfer number.

**`halow-link-watch` cannot be pointed at this board.** Its unit requires
`/sys/class/net/halow0` and its default interface is `halow0`, while this board's
radio is `wlan0` — so it cannot run here, by construction. Do not set
`HALOW_WATCH_IFACE=wlan0` for it, or it gains the reboot path it currently lacks.

---

## Current state, as of 2026-10-29 (01:30)

> ### ⛔ THE BOARD IS DOWN — bench power cycle required
>
> **As of the end of the 2026-10-28/29 session the Alta is UNREACHABLE.**
> This is **wedge occurrence 3 of 3** (see the README's wedge section for the
> full fingerprint): the AP holds the Alta's station entry associated at
> −2 dBm but with `inactive time` **302,180 ms**, `iw dev wlh0 link` reports
> **"Not connected."**, AP→Alta ICMP is **100 % loss**, and SSH times out
> during banner exchange (3 attempts over ~90 s). It followed a long run of
> back-to-back **30–45 s uploads**, so it is the same sustained-traffic
> trigger as the previous two.
>
> **No remote recovery was attempted**, per the standing rule: there is no
> remote reset path (no `rmmod`/`modprobe morse`, no watchdog, no warm
> reboot) and **a power cycle is only legitimate at the bench with console
> access**. **The board must be power-cycled physically before anything else
> can be measured.**
>
> **First action on the next session: go to the bench.** The plan is in
> "THE NEXT EXPERIMENT" below — and it includes a **same-boot baseline**
> before the pull-up, because there is no comparable before-value on the
> coming boot (the board wedged after the accounting run).
>
> **The AP's own state at the time was consistent with NORMAL, not with a
> fault** — an AP with no associated client is *expected* to show `morse0`
> DOWN, an empty rate-control table and an empty per-peer queue view while
> continuing to beacon. Its cumulative counters were intact (`Data Tx` frozen
> at 1,794,256 across three reads while `Beacon Tx`/`Command Tx` kept
> climbing, so **no driver re-init**), and it **logged nothing** after
> uptime 197,910 s. **Do not assume the AP is at fault** — but note the one
> piece of hard evidence: the AP's transmit queue toward the Alta had been
> **undrained at 48 entries (max 90)**, i.e. all of the AP's unicast HaLow
> traffic queued toward a peer that was not answering. **Before measuring,
> check that the AP has a client associated** — one command
> (`ap_info`'s `Num assoc STAs`, `iw dev wlh0 link`). The AP's usable
> instruments are its own debugfs (`mmrc_table_csv`, `page_stats`,
> `skbq_mon`), read **without `sudo`**; its `iw` and netdev counters are
> useless for the HaLow link, and there is no `/sys/module/morse` there
> (built into the kernel).

**The board was UP on a NEW boot at the start of that session.** It was
power-cycled at the bench and came
back on boot **`b8bf5207-67be-4159-a2e9-dcf514ec9fe6`** — a new id, which
is what criterion H needs (no result had been shown to reproduce across a
cycle until now). Post-boot state, captured before any traffic:

| | |
|---|---|
| `srcversion` | `44F8DA607456487060B8478` — the busy-poll build **loaded** |
| `poll_bytes` | 8 |
| boot-health gate | **0** failures in the first 60 s |
| chip-BUSY | waits 139 → 173, polls = waits, **timeouts 0** |
| **idle IRQ** | **16,930/s** then 16,761/s — the storm is unchanged |
| `gpio-567` | **`lo`** — SPI_INT still asserted |
| link | Connected, signal −8 dBm |

**The wedge's cause was never adjudicated** and no longer matters for the
plan: the first outage (2026-10-28 ~22:40) followed ~160 s of continuous
upload and ran the **pre-port** build; the second (~00:45) followed ~90 minutes
of near-continuous upload and ran the ported build. **The poll setting
differed between them, so neither the poll nor the backport is the trigger** —
two different driver builds, the same wedge, both after sustained traffic.
`bootstatus` cannot settle it, because a physical power cycle clears the
reset-reason latch.

**The investigation's central question is now answered** (see step 2): the
storm's register reads occupy **41.3 % of the window exclusively** under load,
with **~92 % of payload transfer time overlapped by them** — contention
amplification, not a fixed tax. (A traced interval includes *waiting* for the
chip, not just clocking, so say "the union of traced in-flight intervals"
rather than "the bus is saturated".)

**Caveat on the cold cycle:** a new boot id proves a *reset*, not that it was
a *power* cycle. If the board was power-cycled, the numbers are comparable to
a clean cold boot; if it came back by itself, treat that boot as a warm reset
and label its numbers as such.

**The wedge fingerprint, for recognising it next time** (the board is currently
up, so this is for the next outage):

| Signal | Value when wedged |
|---|---|
| Station entry | **present**, `connected time` **still climbing** → no re-association |
| `rx bytes` / `rx packets` | **frozen** (600,601,158 / 390,801) |
| `tx failed` | frozen (347) |
| ICMP to the station | 100 % loss |
| `ip neigh` | `STALE` on `br-lan`, `FAILED` on `phy1-sta0` |
| SSH | fails — but whether the TCP connection is *accepted* is **not established**: the `ProxyCommand`'s own failure also surfaces as a banner timeout |

**Recovery is a physical power cycle at the bench.** Do not attempt a watchdog
reset, an `rmmod`, or a GPIO toggle — the GPIOA_9 path needs the `spi1.0`
unbind that caused a kernel Oops on 2026-10-27.

**When it returns, the first two commands are:**

```sh
cat /sys/module/morse/srcversion                # expect 44F8DA60
cat /proc/sys/kernel/random/boot_id            # a NEW id proves a genuine cold cycle
```

The new boot id is what criterion H needs — no result this session has been
shown to reproduce across a cycle.

**Then run the tracepoint bus-occupancy split FIRST — not a throughput
campaign.** The board wedges under sustained upload, so the measurement that
needs a live board is worth more than another set of Mbit/s figures, and the
load must be kept light while doing it (step 2).

**The headline finding: the lossier rate is not the slower one.** On the MCS2
carrier the controller's view is accurate (`Evidence = 100`, `Average = 96`
against an observed 95.5 %) and the retry gap is **4.5 %** with **0** MPDU
failures. But the **best** throughput of the session was measured on the
**MCS3** row with its ~17–21 % gap: **3.10 Mbit/s** with
`back_mpdu_fail = 6`. The MCS2 rows at 4.5 % never exceeded ~3.1 either. So
**the MCS3 loss does not cause the throughput dips** — that reading is
**withdrawn**.

What survives: the carrier **oscillates** (idx 17 / 22 / 23 across windows,
with the guard interval switching LGI↔SGI mid-session), the retry rate is
**rate-dependent** (MCS2 ~4.5 %, MCS3 ~17–22 % with MPDU failures recorded on
MCS3), and the link's own spread is **2.67–3.11 Mbit/s on a fixed
configuration** — wider than any effect being chased. **Characterise that
spread before chasing anything else.**

For context only, **not** as a measurement of today's link: the AP historically
reported `RX MPDUs with FCS fail` at ~14 %. That counter's reading command is
**not recorded anywhere in this repo** and the name exists in neither current
driver build, so it cannot be re-read on this pair — see the README's caveat.

**Two measurement traps, both of which cost real time here:**

- **The `A`/`B`/`L` markers are not a stable selector** for the carried row — the
  marker was seen on idx 23 while it was `L` and idle, and on idx 17 while it
  carried. Identify the carrier by **diffing `mmrc_table_csv`'s per-row
  `total_attempts`/`total_success` before and after the transfer** — it prints
  **all 32 rows**, so the index-keyed diff is sound even when the carrier
  changes mid-window. **Do not use the `Last Attempt` column** (it is the last
  *cycle's* attempt count and reads 0 in most snapshots even while traffic is
  flowing) and **do not diff the abridged table by index** (it prints only the
  5 *selected* rows, so a row entering or leaving that set mid-window yields
  impossible negative deltas). Annotate every throughput number with the
  carried row and **its `max`** (the theoretical rate — **never the `avg`
  column, which is a rolling empirical average**). Today's 2.67–3.11 Mbit/s is
  **32–53 % of `max`** depending on the row carried, and the row was not
  recorded per arm — so **no single percentage may be quoted for those
  figures**.
- **Never run overlapping transfers against the AP's single iperf3 server.**
  Failures then read as `Connection reset by peer` or `the server is busy
  running a test`, and look exactly like a link wedge. Two of this session's
  A/B campaigns had that contention, so the poll's effect is reported as
  *inconclusive-to-neutral* (below the link's own spread), not as a clean
  null. **A failed iperf3 run is not evidence of a wedge** — check
  `connected time`, the AP's server and an ICMP ping first.

---

## Order of work

### 0. Confirm the state; do not disturb the board

```sh
cat /sys/module/morse/srcversion   # 44F8DA60 = the built backport is running
```

**Also verify the AP's iperf3 server before the first transfer** — it was
started by hand and does not survive an AP reboot, and a missing server
produces a connection refused that could be misread as "no throughput":

```sh
ssh root@192.168.1.235 'pgrep -af iperf3; netstat -ltn | grep 5201'
# if 5201 is not listening:
ssh root@192.168.1.235 'iperf3 -s -D -p 5201'
```

**Do not power-cycle** and **do not re-run the busy-poll A/B** — both are settled.
Do not `rmmod`/`modprobe` the radio under any circumstances. **Run one transfer
at a time**: the AP's iperf3 serves one client, and overlapping clients produce
`Connection reset by peer` or `the server is busy running a test`, which look
exactly like a link wedge.

### 1. DONE — the spread is NOT rate selection; contention is the lead

The link's own spread on a **fixed configuration** is **2.67–3.11 Mbit/s** —
wider than any effect being chased. **Four rounds of a 20 s upload with the
rate table sampled either side** (carrier = the row whose `total_sent` moved):

| Round | Uplink | Carrier | Δ attempts |
|---|---|---|---|
| 1 | **3.08 Mbit/s** | idx 23 (MCS3 4 MHz SGI) | +5,787 |
| 2 | **2.40 Mbit/s** | idx 23 (MCS3 4 MHz SGI) | +21,443 |
| 3 | **3.03 Mbit/s** | idx 23 (MCS3 4 MHz SGI) | +5,579 |
| 4 | **2.19 Mbit/s** | idx 23 (MCS3 4 MHz SGI) | +3,128 |

**The carrier was index 23 in every round and the throughput still varied
2.19–3.08 Mbit/s — a 29 % spread on an unchanged rate row. So the spread is
NOT rate selection.** The idle rate-ladder walk is real, but at idle the `A`
marker was following the *probe* row (index 23 gained only +0/+16 attempts
while index 29 gained +103), so the carrier did not move there either.

**Contention is therefore the leading explanation**, consistent with the bus
measurement (the storm's reads occupy 41.3 % of the window exclusively under
load; 92 % of payload transfer time has storm reads inside it). **The ~1
Mbit/s residual is not a rate-selection artefact and remains unexplained.**

**Two rules for reading the rate table.** (1) **The `A` marker is reliable
while traffic is flowing** — in all four pairing rounds it was on index 23 and
index 23's counters were the ones moving — **but at idle it tracks
`best_tp` and can sit on a row carrying only probe traffic, or vanish
entirely.** Identify the carrier by the row whose `total_sent` moves **during
a transfer**. (2) **The column headed "Average" prints `prob`,** the driver's
own probability estimate, **not** a throughput average and **not** a success
ratio — it reads 100 on rows whose success ratio is 82.5 % and 84.6 %. Compute
the success ratio yourself from fields 12/13.

**The carrier row during a transfer is now measured** (2026-10-29, boot
`b8bf5207`, a 25 s upload):

| | |
|---|---|
| carrier | **index 23, MCS3 4 MHz SGI** |
| `Evidence` / `prob` | **100** / **80** |
| true success ratio | 9,670 / 11,430 = **84.6 %** |
| MPDU success / fail | 4 / 0 |
| `Data Tx` pages | 12,919; `Queue stop` **241 (1.9 %)**; `Page write fail` **0** |
| uplink | **3.00 Mbit/s** = **38 %** of the MCS3-SGI `max` (**7.80**) — *not* of the `avg` column |

> **The column headings lie — read them from the driver.**
> `mmrc_debugfs.c` prints `SS MCS BW Guard Selection Index Evidence Average
> Retry Success Attempt Success Attempt Success Fail` and fills them with
> `evidence`, `prob`, `sent - sent_success`, `sent_success`, `sent`,
> `total_success`, `total_sent`, `back_mpdu_success`, `back_mpdu_failure`.
> **The column headed "Average" prints `prob`, and "Retry" prints
> `sent - sent_success`.**
>
> **`prob` is NOT a success estimate** — it reads **100** on rows whose own
> success ratio is **82.5 %** (index 22: 1,396/1,692) and **84.6 %**
> (index 23). The driver tracks `tb->best_tp` and `tb->best_prob` as
> **separate** selections (`mmrc_debugfs.c:172,267,301,381`), so **`prob` is
> the probability-based ranking metric `best_prob.index` is chosen on.**
> **Compute the success ratio yourself from fields 12/13.**

**The rate controller re-selects on probe evidence alone, with the link
idle.** Four rate tables over ~2 minutes on this boot, **no user transfer**
(idle IRQ steady at 16,787/s):

| Time | `A` row (the controller's selection) | that row's totals |
|---|---|---|
| 00:51:15 | idx 23 (MCS3 SGI) | 9,713 / 11,481 |
| 00:52:15 | idx 29 (MCS4 SGI) | 84 / 336 |
| 00:52:37 | idx 23 (MCS3 SGI) | 9,727 / 11,497 |
| 00:53:23 | **idx 17 (MCS2 SGI)** | 1,294 / 1,361 |

**The `A` selection went 23 → 29 → 23 → 17 at idle.** **`A` is
`best_tp.index` — the controller's choice — and `L` is the look-around probe
row.** The carrier's identity **must be re-read per window**: at idle the
marker can point at a row carrying nothing (index 29 held 336 attempts
against index 23's 11,497), and index 23's own counters moved only **+0** and
then **+16** attempts across the whole period while index 29 gained **+103**
(the probe). So **the carrier did not move at idle** — the marker was
following the probe row. **Do not conclude the carrier followed the
selection.**

**Two further facts from the same sampling.** The **IRQ rate is constant at
~16,630–16,887/s regardless of which rate is selected** — so the storm's
*interrupt rate* is independent of rate selection. **Its bus cost is not
fixed**: it rose from 24.0 % of the window idle to 41.3 % under load. And
the **`A` marker can vanish entirely from a table or sit on a row with 6
attempts**.

**The run-to-run throughput spread is NOT a rate-selection effect** — see the
pairing measurement in the section above: the carrier stayed on index 23
across a 2.19–3.08 Mbit/s spread.

**Two rules for reading that table.** (1) **Find the carrier by the row whose
`total_sent` moves during a transfer** — the `A` marker is reliable *while
traffic flows* (in all four pairing rounds it was on index 23 with index 23's
counters moving) but not at idle. (2) **Criterion E's denominator must be
re-read per window** from the model's own row for the rate actually carried,
and every throughput number must carry that row with it.

### 2. DONE — the split is measured: it is the storm, and it is contention

**Measured 2026-10-29 on boot `b8bf5207`, two matched 20 s captures** (one
with traffic, one without), analysed by the **union** of the traced in-flight
intervals — not their sum, because the intervals overlap and the storm's
reads are issued *inside* payload transfers:

| | **Idle** (19.96 s) | **Under load** (20.55 s) |
|---|---|---|
| small reads (≤32 B) | 91,590 → 4,590/s | 67,349 → 3,278/s |
| payload transfers (>128 B) | 219 → 11/s | 8,004 → 390/s |
| mean cost per small read | **52 µs** | **287 µs** |
| union of all in-flight | 24.3 % | **98.4 %** |
| payload only | 0.2 % | **4.4 %** |
| small/mid only | 24.0 % | **41.3 %** |
| both (overlapped) | **0.0 %** | **52.7 %** |

**The storm's own rate barely changes** (4,590/s idle vs 3,278/s loaded).
What changes is the **cost of each read: 52 → 287 µs, 5.5×**. And the
overlap is **0 % at idle, 52.7 % under load** — with no payload, storm reads
never overlap anything; the overlap appears only when payload is present.
**That is the contention signature**: payload transfers and the storm's
register reads serialise on one controller lock, and **~92 % of payload
transfer time has storm reads issued inside it**.

**So the storm is a large standing tax (24 % of the window even at idle),
which roughly doubles under load (41 %), and it is the serialisation that
must be fixed** — the storm's interrupt-driven `spi_reg_read_*` path must stop
competing with the payload path. That points at the **card-status path** and
the **GPIOA_9 bias**.

**But it is not a complete explanation**: with the carried row's `max` of 7.80 Mbit/s
for the MCS3-SGI row against ~3.0 Mbit/s measured, **~40 % of `max` is still
unreached**, and the rate-dependent retry rate (16–19 % on MCS3 rows) and the
unused airtime (~46 % of the window) both sit inside that gap. **The storm's
share of it is not apportioned.**

**Caveats that must travel with these numbers:** a traced interval includes
the *waiting* for the chip, not just the clocking (287 µs against ~16 µs of
actual data at 16 MHz), so say "the union of traced in-flight intervals", not
"the bus is busy"; and **event loss is unmeasurable on this kernel** (no
`trace_stat/overrun`, no per-CPU overrun column), so the trace is an
undercount — the counts and ratios are exact, the percentages are lower
bounds, and the capture fraction has since been measured (see below).

**And the trace IS lossy, state-dependently.** Comparing the traced small
(≤32 B) read rate against the **actual** read rate from the function trace:

| | actual reads/s | traced small reads/s | capture |
|---|---|---|---|
| idle | ~17,561 | 4,590 | **~26 %** |
| under load | ~4,267 | 3,278 | **~77 %** |

**The tracer drops most events at idle** — most likely ring-buffer overrun,
since idle has the higher event rate. So **every bus percentage (24.3 %,
41.3 %) is a lower bound**, and the traced mean interval is an
**upper-biased** estimate of per-read occupancy. Multiplying the traced mean
by the *actual* read count gives a figure that is **legal at idle**
(17,561 × 52 µs = 91 %, corroborated by the CPU measurement: 8.6 µs of CPU
inside a 52 µs interval means ~43 µs blocked per interrupt) but
**double-counts queueing when loaded** (4,267 × 287 µs = 122 %). **The 27 %
figure is NOT a driver behaviour**: the function trace shows the driver
performs **~1.00 read per interrupt** at idle (87,804 reads / 87,613 handler
calls) — it is the *tracepoint* that misses most of them.

**THE STORM IS A CONTINUOUS SPURIOUS-INTERRUPT LOOP.** Measured on boot
`b8bf5207`:

| | IRQ rate | handler calls / 5 s | `reg32_read` | reads/interrupt | IRQ-thread CPU | CPU per interrupt |
|---|---|---|---|---|---|---|
| **idle** | **~17,400/s** (flat over 7 windows) | 87,613 | 87,804 | **1.00** | **15.0–15.3 % of one core** | **8.6–8.7 µs** |
| **under load** | 1,103 – 9,012/s | 20,000 | 21,333 | **1.07** | 3.5–7.0 % of one core | 12–32 µs |

The chip's `INT1_STS` reads **0** while the line asserts ~17,400 times a
second — a **level-triggered spurious loop**. The IRQ thread's own CPU time
(15 % of a core at idle, consistent with the earlier ~13.5 % measurement)
confirms it independently: at 8.6 µs of CPU per interrupt the handler spends
most of its time **waiting**, not computing.

**Traffic slows the storm; it does not remove it.** The count falls to a
variable band of **1,100–9,000/s** under load (four runs: 8,012→4,050→1,834,
2,721→9,012, 1,419–1,993, 1,103→5,834 — **no ordering established**) and is
back at ~17,400/s within ~6 s of traffic stopping. **The demand is continuous
in both states.** Whether the reads get slower because the bus is busier, or
the line asserts fewer times because each assertion takes longer, is **not
established**.

**The real data path is barely involved.** `morse_pageset_irq_handler` fires
only **~18/s** during a 2.4 Mbit/s upload against ~390 payload transfers/s
and ~4,267 register reads/s — **~11 reads per payload transfer**. The storm
is essentially all of the interrupt load and it is crowding out the path that
carries data.

**Consequences.** The claim "the storm is idle-driven, so it cannot explain
the throughput deficit" is **wrong** — the storm is continuous and present
under load, only slower. The claim "traffic suppresses the storm" is **also
wrong**. **The GPIOA_9 pull-up is a genuine throughput lever**, attacking the
mechanism in both states. The busy-poll backport still does not touch the
storm.

**The instruments are ready and self-tested:**
`halow-bus-split.sh` (capture + pairing) and `halow-bus-union.sh` (the union
decomposition — the first script's summed durations are meaningless, they
exceed 100 % of the window). Both must be copied to the board; run
`--selftest` first and require `SELF-TEST PASSED`.

**With the serialisation named, the second-order quantity is** the **retry gap
on the carried row**, readable on the Alta alone:

```sh
sudo -n cat /sys/kernel/debug/ieee80211/phy1/morse/mmrc_abridged_table
```

Read it **within a single snapshot during traffic** and take the row whose
row moves in a before/after `mmrc_table_csv` diff (see criterion E). Its retry gap is
`1 - (field 12 / field 13)` — `total_success` over `total_sent` — and the
`back_mpdu_*` fields (14/15) are the MPDU-level view. **Read them on the row
that is carrying**, not on the row with the largest cumulative count.

The open question that remains: **why does the controller climb into MCS3,
where one frame in five is retried, and what does its own `Evidence`/`Average`
say there?** On the MCS2 carrier its `Average` read 96 against an observed
95.5 % — accurate. On MCS3 the picture has not been read yet on an active row.

### 3. Attack the storm separately

The storm is a continuous spurious-interrupt loop, unchanged by the backport: ~17,400/s at idle with
`gpio-567` idling `lo`, where the AP idles `hi`. The card's status registers all
read 0 (`INT1_STS`, `INT2_STS`, `TRGR1_STS`, `TRGR2_STS`) while the line is
asserted. The remaining candidates are the **card-status path** and the
**GPIOA_9 bias** — the `halow-hc01p.dts` pull-up group, now the next lever
since the backport is spent. (`BIC|ECSI` is **not** a candidate: that SDIO
interrupt hypothesis is retracted, and the AP's build shares the enable without
storming.) `spi_reg_read_lost` and `_recovered` are both 0, so the status reads
succeed while returning 0: the fault is electrical or in the card's status
path, not in a failing register read.

**Before spending a power cycle on the GPIOA_9 pull-up, read the pins on the
idle board** — the README records that the pin's true function is unconfirmed,
so this is free now and a guess would cost a cycle:

```sh
sudo -n cat /sys/kernel/debug/gpio | grep -E '567|570'   # 567 = SPI_INT, 570 = BUSY
```

**But note: `gpio-570` does not exist on this board.** Measured 2026-10-28: the
debugfs dump lists `gpio-567` (`mm610x_spi_irq_gpio`) and no `gpio-570`, and
line 58 of the periphs bank is **not exported by any driver**, so its level
**cannot be read from Linux at all** — `value` and `direction` do not exist for
it, and it is absent from the pinmux/pinconf debugfs as `GPIOA_9`. So the
"read BUSY first, then decide" test is **not executable as written**; the
pull-up has to be tried and the boot watched, or the pin must be read with
hardware (a scope or a meter).

What *is* readable and already points the same way: the DTS's own comment
says these pads default to a **60 kΩ pull-down**, and the overlay's pull-up
group covers **GPIOA_1** (RESET_N) and **GPIOA_6** (SPI_INT) but **not
GPIOA_9** (BUSY) — so BUSY sits on a pull-down while the card may drive it
open-drain. And `gpio-567` (SPI_INT) idles **`lo`** despite being in the
pull-up group, which is the storm's signature: the card is holding the
open-drain line asserted while its own status registers read 0.

**THE NEXT EXPERIMENT — at the bench, with console access.** The board is
currently wedged (see the README's wedge section: occurrence 3), so it needs
a **physical power cycle at the bench** — there is no remote reset path and
none should be attempted. Use that visit for one change:

1. **Take a SAME-BOOT BASELINE FIRST**, before touching the DTS: on the
   freshly booted board, run one 30 s upload and record **the carrier (from
   a `mmrc_table_csv` before/after diff), that row's `max`, and the
   Mbit/s**. **This step is not optional** — the board wedged after the
   accounting run, so there is **no comparable before-value on the coming
   boot**, and falling back to the historical figures would repeat exactly
   the cold-controller confound this file already records having cost a
   cycle. **Record the boot id too** — criterion H needs it.
2. **Apply the GPIOA_9 pull-up** (`halow-hc01p.dts` pull-up group, which
   currently covers GPIOA_1 RESET_N and GPIOA_6 SPI_INT but **not** GPIOA_9
   BUSY). The BUSY pin cannot be read from Linux — `gpio-570` does not exist
   on this board — so this has to be tried and the boot watched.
3. **Re-measure the same 30 s upload on the same boot** and compare against
   step 1's baseline.

**Acceptance is NOT "the IRQ rate fell".** It is: **the residual — measured
throughput against the carried row's `max` — improves**, measured with the
same method (a before/after `mmrc_table_csv` diff for the carrier and its
`max`, the same 30 s iperf3 window, the same boot). **A falling IRQ rate with
an unchanged residual means the fix did not touch throughput**, and that
outcome must be reported as such rather than as a win.

**And it must not be claimed in advance.** The storm is a *confirmed* CPU and
robustness defect (15 % of a core at idle, ~1.00 driver read per interrupt,
~4,267 register reads/s under load against ~390 payload transfers/s — about
11 : 1), but its **share of the throughput residual is not apportioned** — the
retry rate (16.5 %) and the unused airtime (46 %) sit in the same gap. The
pull-up is justified as a **robustness and CPU fix** first; treat any
throughput improvement as a measurement to be made, not a prediction.

### 4. Choose the next lever from what the counters say

| Observation | Reading | Next lever |
|---|---|---|
| SPI bus duty **15.6 %**, `Queue stop` **1.61 %**, `Page write fail` 0 | the TX page path and the 16 MHz clock are **ruled out** as the ceiling, by arithmetic | **do not re-test** the page handoff or the clock. **The split is DONE** — the storm's reads take 41.3 % of the window exclusively under load (a lower bound) and ~92 % of payload transfer time has storm reads inside it, so the ~84 % of wall clock is **not** idle airtime. **But the storm's share of the throughput residual is NOT apportioned** — the retry rate (16.5 %) and the unused airtime (46 %) sit in the same gap |
| Retry rate high on MCS3 (**16–19 %**: MCS3 rows at 83–84 % success), lower on MCS2 (**~6 %**: ~94–95 % success); the controller climbs to MCS3 anyway | the retry rate **is** a candidate — it is what the Mbit/s measures | **read it under the storm** — the global rate is already measured (**16.5 %**); what is missing is the *per-row* rate under the storm, from a before/after `mmrc_table_csv` diff |
| Throughput varies 2.19–3.08 Mbit/s with the carrier **unchanged** (index 23 in all four pairing rounds) | **rate selection is RULED OUT** as the cause of the spread | the spread is contention, not rate selection. **~40 % of the carried row's `max` (7.80) is unreached** and its causes are not apportioned |
| **Downlink regressed 5.67 → ~3.2** while the uplink's absolute range is unchanged (2.65–3.14 historical, 2.47–3.11 today) | a real, direction-specific regression — the uplink is at its historical norm | **this is the one clear open anomaly**: bisect recent driver/config changes, **not** the SPI clock. Note the iperf tool must be labelled (the AP has had iperf3 since 2026-10-28 06:10) |

Apply **one** change per cycle. The whole point of this plan was keeping each effect
attributable; bundling changes destroys that.

### 5. Record everything, in the README

For each cycle: the boot-health gate, the IRQ rate before and after, the gpio idle
level, both directions with the tool and window stated (iperf3 vs iperf2 are **not**
comparable and must be labelled — the AP has had **iperf3 3.22** since 2026-10-28
06:10, so runs after that are iperf3 and ARE comparable to the historical
figures), the chip-BUSY counters and their delta, the AP-side link counters with
the exact command used, and the carried rate.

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
