# Alta (Libre Alta) HaLow radio: SPI performance patch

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

`spi-meson-spicc-fast.c` is Libre's driver with three changes:

1. **Cache the SPI clock rate.** `clk_set_rate`/`clk_get_rate` are only called
   when `xfer->speed_hz` actually changes (`cached_req_hz` / `cached_eff_hz`
   added to `struct meson_spicc_device`).
2. **Private compatible string** `alta,meson-g12a-spicc-fast` so the built-in
   `meson-spicc` driver never claims the controller, and the driver name is
   `meson-spicc-fast`. Built as an out-of-tree module; no kernel image change.
3. `xfer->effective_speed_hz` is set from the cached rate so the IO-delay
   programming keeps working.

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

The clean 10-minute upload came from a boot with **no errors in the first
60 s**. That is the real gate on health, and it is the first thing to check
after a cold power cycle:

```sh
journalctl -k -b --since "-60s" | grep -c "dm_read failed\|reg32_write failed"
```

A dedicated AP-restart test would need a boot whose first 60 s are error-free,
then restart `hostapd_s1g` on the AP, then run a clean 10-minute upload with
nothing else changed.

## Status — read this first

**Current status: HaLow associates with the replacement card.** After two
failed boots, the operator reseated the HAT and replaced the Seeed Studio
HaLow card. The new boot (`f7e18c88-e23c-4011-8546-419df76d2881`) loaded
the baseline module (`F6FAF26BBF4C459B89618F7`) and associated with the AP.
Both the card and seating changed, so the cause of the earlier failure
cannot be isolated.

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

**Packet-size and trace evidence (GPIO-CS boot).** The AP captured two
1024-byte-payload echo requests on `wlh0`; neither appeared on the Alta's
`wlan0`. Both 768-byte-payload requests appeared and were answered. With a
`spi_transfer_start`/`spi_transfer_stop` trace on `spi1.0`, the failing
1024-byte ICMP exchange produced `fn=2`, block mode, two 512-byte blocks.
On the retried transfers the transfer buffer began with `0x01` at offset 0
and the same `0x01` at offset 8; the driver samples the first non-`0xff` byte
and aborts. Earlier retries had `0x00 0x00` at offset 8. A data token,
`fe aa 00 62 ...`, was visible later in the same 1199-byte transfer.

This supports a response-sampling or receive-path fault, not a missing
packet. The trace was one exchange on one boot; the exact mechanism is not
established, and no protocol-parsing change was made.

The two preceding boots, using the experimental module
(`735B34DF8F6ABD108F19EFD`) and the baseline module respectively, returned
all-zero SPI responses and failed chip identification (`ret:-5`) before
firmware loaded. On the baseline failure the controller reported 22 transfers
without SPI errors or timeouts. The four SPI pins were muxed to the
controller; RESET_N and SPI_INT read high after the failed probe.

The baseline module is installed and running; the experimental binary is
saved as `~/halow/alta-pi/morse-tailblk-735B34DF8F6ABD108F19EFD.ko`.
Running `install.sh` would replace the baseline with the experimental source.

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

GPIO CS remains live until the next power cycle. The native-CS overlay has
been restored at `/usr/local/lib/halow/halow-hc01p.dtbo` for the next boot.
The candidate source and binary remain at
`~/halow/alta-pi/halow-hc01p-gpio-f7e18c88.{dts,dtbo}`; the native backup is
`~/halow/alta-pi/halow-hc01p-native-b78d4611.dtbo`. Do not reapply an overlay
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

## Install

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

## Last-tested configuration

`/etc/modprobe.d/morse-debug.conf`:

```
options morse spi_clock_speed=16000000 default_cmd_timeout_ms=3000 spi_dump_init=2 \
  spi_short_read_extra_bytes=0 spi_fail_dumps=32 spi_post_write_status_bytes=4 \
  spi_pre_xfer_delay_us=0 spi_dm_read_retries=4 tx_status_lifetime_ms=250
```

The HaLow address is DHCP-assigned and the radio's MAC is random per boot, so
**read the address at runtime** (`ip -4 -o addr show wlan0`), never hard-code it.
