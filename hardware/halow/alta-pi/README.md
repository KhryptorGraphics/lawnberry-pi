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

**Resolved: the wedge was caused by forcing `spi_inter_block_delay_bytes=64`,
a setting added during this session. With it back at the driver default the
card is stable, reproduced on a second cold boot and with the other changed
variable isolated live.**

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

**Throughput ceiling (boot 07:04, 4 MHz channel): TX-credit starvation
from missing TX statuses. Mitigation measured and shipped; the cause of the
missing statuses is still open.**

What is established, all on the same boot:

- Not the air: `mmrc_abridged_table` shows MCS 7 at 96 % MPDU success
  (104,070 / 108,595). Not CPU (both idle). Not TCP: BBR (1.50) was slower
  than cubic (1.94), and UDP at 8 Mbit/s offered reaches the same ~3.1
  Mbit/s as TCP with the mitigation. Not TX power: 10 dBm (1.32) was slower.
  Not the SPI clock: 8 MHz fails init (CMD63 `0x02`, `probe failed -5`).
- The limit: `page_stats` `Stale tx status flushed: 21,095` of
  `Data Tx: 188,399` (11 %), `Queue stop: 4,107`. A frame whose TX status
  never arrives holds its TX credit for `tx_status_lifetime_ms` (Morse
  default 15 s). The stale rate is a fixed ~13 % of frames at any packet
  rate (14/s under TCP, 43/s under UDP).
- A late status is harmless: after the flush it hits
  `"No pending pkt match found"` (skbq.c:513) and is skipped, so a short
  lifetime cannot cause a phantom completion.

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

`tx_status_lifetime_ms=250 spi_dm_read_retries=4` is in `morse-debug.conf`
(`tx_status_lifetime_ms` is an upstream `skbq.c` parameter, not one of this
repo's). It shortens how long a missing status holds credit; it does not
make statuses arrive.

**Why statuses go missing — open.** The first hypothesis (status pages lost
to failed byte-mode CMD53 reads, dropped by `morse_pagesets_read_page()`)
is **not supported**: retries 0 → 4 cut lost reads 3× without changing the
stale rate, and Δstale/Δlost ≈ 1.9 — so dropped pages account for under
10 % of missing statuses. `morse_spi_reg32_read` never exhausts its retries
(0 this boot), so the bypass-pointer read is clean. Remaining candidates:
the chip never reports a status for a fixed fraction of frames (firmware),
or the 4-deep bypass kfifo (`chip_if.h:15`) overflows — its `kfifo_put`
return is only `WARN_ON`'d; grep dmesg for that warning under load.

`morse-spi.c` has `spi_block_mode_tail` (default **off**, runtime 0644):
read a page's byte-mode tail as one 512 B block into a bounce buffer and
copy out only the requested bytes, falling back to byte mode if the block
read fails. Byte-mode reads are the only failing class on this host (all
1,812 failures <512 B, zero block-mode). It targets the **download stall**
(a read-path problem), not upload. Validate under load with `Invalid
checksum` staying at 0 (any address shift corrupts every page checksum)
before enabling it in the config. The unpatched upstream `spi.c` is kept on the
board as `~/halow/morse-0.20260728-mm6108/spi.c.pre-tailblk` (and `install.sh`
writes a dated `spi.c.bak-*` on every run).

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

**Every failing read is a short (non-block) CMD53** — lengths 1, 4, 8, 20, 40,
56, 72, 76, 80, 88, 104, 224 bytes, no 512-byte block reads. `morse_spi_cmd53_read`
lays the transaction out as: command, then 4 bytes reserved for the R1 reply,
then the data/token clocking window. The reply is therefore sampled
**before** any data bytes are clocked.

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
| `spi_dm_read_retries` | 4 (**0 in the working config**; shown harmless live) | re-issue a failed bulk data (page) read |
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

## Working configuration

`/etc/modprobe.d/morse-debug.conf`:

```
options morse spi_clock_speed=16000000 default_cmd_timeout_ms=3000 spi_dump_init=2 \
  spi_short_read_extra_bytes=0 spi_fail_dumps=32 spi_post_write_status_bytes=4 \
  spi_pre_xfer_delay_us=0 spi_dm_read_retries=4 tx_status_lifetime_ms=250
```

The HaLow address is DHCP-assigned and the radio's MAC is random per boot, so
**read the address at runtime** (`ip -4 -o addr show wlan0`), never hard-code it.
