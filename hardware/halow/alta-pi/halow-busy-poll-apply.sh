#!/bin/sh
# Apply the chip-BUSY poll backport on the Alta and measure the result.
#
# ONE board visit, in two halves separated by a cold power cycle.
#
#   Part 1 (before the power cycle):
#       copy this repo's hardware/halow/alta-pi/morse-spi.c,
#       morse-debug.conf and spi-meson-spicc-fast.c onto the board,
#       replacing the files in /home/ubuntu/halow/alta-pi/, then:
#       sudo sh ~/halow-busy-poll-apply.sh build
#
#   ... power-cycle the board ...
#
#   Part 2 (after the power cycle):
#       sudo sh ~/halow-busy-poll-apply.sh measure <AP_IP>
#
# Part 1 refuses to build unless the board's morse-spi.c is byte-identical to
# the patched file in this repository, because install.sh copies that file
# over the Morse tree's spi.c before the build. A wrong or unpatched file
# therefore fails loudly instead of silently installing an unpatched module.
set -u

TREE=/home/ubuntu/halow/morse-0.20260728-mm6108
REPO=/home/ubuntu/halow/alta-pi

# sha256 of hardware/halow/alta-pi/morse-spi.c in this repository.
EXPECT_SHA=3142d3f8a355000f6f1c5cf119e0da2bb9fd78fb4d5fbf7bfbb00fe44fb5e3b2
# sha256 of hardware/halow/alta-pi/morse-debug.conf in this repository.
EXPECT_CONF=b7aa3e1415573dd7aa5b18c47c010f28cd85c10eed4b2a02572f9ee8aa6bc136
# sha256 of hardware/halow/alta-pi/spi-meson-spicc-fast.c in this repository.
# install.sh builds this module too, so an unverified copy would silently
# build the controller driver without the DMA-tail fix.
EXPECT_SPICC=55d0debd94f25200c31aac19892b3f194a6184eb8584c7062d9f3187389149e1

say() { printf '\n===== %s =====\n' "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

part_build() {
say "1. pre-flight"
[ -d "$TREE" ] || die "Morse tree $TREE missing"
[ -f "$REPO/morse-spi.c" ] || die "$REPO/morse-spi.c missing"
[ -f "$REPO/morse-debug.conf" ] || die "$REPO/morse-debug.conf missing"
[ -f "$REPO/spi-meson-spicc-fast.c" ] || die "$REPO/spi-meson-spicc-fast.c missing"
command -v dtc >/dev/null || die "dtc missing"
command -v make >/dev/null || die "make missing"
echo "kernel: $(uname -r)"
echo "tree:   $TREE"
echo "repo:   $REPO"

say "2. verify the transferred files match the patched repository copies"
got=$(sha256sum "$REPO/morse-spi.c" | awk '{print $1}')
echo "morse-spi.c      expected $EXPECT_SHA"
echo "morse-spi.c      on board  $got"
[ "$got" = "$EXPECT_SHA" ] || die "morse-spi.c does not match the patched file. Copy hardware/halow/alta-pi/morse-spi.c from the repository onto the board (replacing $REPO/morse-spi.c) and re-run."
gotc=$(sha256sum "$REPO/morse-debug.conf" | awk '{print $1}')
echo "morse-debug.conf expected $EXPECT_CONF"
echo "morse-debug.conf on board  $gotc"
[ "$gotc" = "$EXPECT_CONF" ] || die "morse-debug.conf does not match the patched file. Copy hardware/halow/alta-pi/morse-debug.conf from the repository onto the board (replacing $REPO/morse-debug.conf) and re-run."
gots=$(sha256sum "$REPO/spi-meson-spicc-fast.c" | awk '{print $1}')
echo "spi-meson-spicc-fast.c expected $EXPECT_SPICC"
echo "spi-meson-spicc-fast.c on board  $gots"
if [ "$gots" != "$EXPECT_SPICC" ]; then
	# The board's copy is the one that built the installed, working module,
	# so it need not be byte-identical to the repository copy. What matters
	# is that it carries the DMA-tail fix - and that must be fatal, because
	# install.sh rebuilds this module from $SRC and would otherwise
	# regress the controller module that is currently installed.
	echo "NOTE: the hash differs (expected $EXPECT_SPICC)."
	# Match the fix expression, not the field name: "words_remain" also
	# appears on unrelated lines, so it would pass on a file that still
	# has the bug.
	if grep -q 'spicc->words - spicc->words_remain' "$REPO/spi-meson-spicc-fast.c"; then
		echo "      It does carry the DMA-tail fix: OK."
	else
		die "spi-meson-spicc-fast.c on the board does not carry the DMA-tail fix. install.sh rebuilds and reinstalls that module from this file, so continuing would regress the controller module that is currently installed. Copy the repository's spi-meson-spicc-fast.c onto the board and re-run."
	fi
fi
grep -q 'morse_spi_wait_chip_ready' "$REPO/morse-spi.c" || die "morse-spi.c has no chip-BUSY wait"
grep -q 'spi_chip_busy_poll_bytes=8' "$REPO/morse-debug.conf" || die "morse-debug.conf does not enable the poll"

say "3. back up the tree's spi.c, then build and install"
[ -f "$TREE/spi.c" ] && cp -n "$TREE/spi.c" "$TREE/spi.c.bak-$(date +%Y%m%d-%H%M%S)" \
  && echo "backup: $(ls -t "$TREE"/spi.c.bak-* | head -1)"
cd "$REPO" || die "cannot cd $REPO"
# MORSE_SRC must reach install.sh through sudo, so it goes on the sudo command
# line rather than in the environment (sudo -E strips it in practice).
sudo MORSE_SRC="$TREE" sh ./install.sh
rc=$?
echo "install.sh exit: $rc"
[ $rc -eq 0 ] || die "install.sh failed - nothing was changed at runtime; read the build error above"

say "4. verify what was actually built and installed"
# install.sh copies $REPO/morse-spi.c over $TREE/spi.c before the build.
grep -q 'morse_spi_wait_chip_ready' "$TREE/spi.c" \
  || die "$TREE/spi.c has no chip-BUSY wait after install.sh - the built module was unpatched"
echo "built spi.c: $(sha256sum "$TREE/spi.c")"
KO="/lib/modules/$(uname -r)/updates/morse/morse.ko"
[ -f "$KO" ] || die "morse.ko not installed at $KO"
ls -l "$KO"
modinfo "$KO" | grep -E "srcversion|filename"
# The modprobe options must be the patched ones AND must be newer than the
# module, otherwise the module can load with the old parameter set (no poll).
gotc=$(sha256sum /etc/modprobe.d/morse-debug.conf | awk '{print $1}')
echo "installed morse-debug.conf: $gotc"
[ "$gotc" = "$EXPECT_CONF" ] || die "installed /etc/modprobe.d/morse-debug.conf does not match the patched file ($EXPECT_CONF)"
if [ /etc/modprobe.d/morse-debug.conf -ot "$KO" ]; then
	die "/etc/modprobe.d/morse-debug.conf is OLDER than morse.ko - the module may load with the old parameter set"
fi
grep -o 'spi_chip_busy_[a-z_]*=[0-9]*' /etc/modprobe.d/morse-debug.conf \
  || die "installed morse-debug.conf lacks the spi_chip_busy_* options"

say "5. DONE - power-cycle the board, then run: sudo sh $0 measure <AP_IP>"
}

part_measure() {
AP_IP=${2:-}
[ -n "$AP_IP" ] || die "usage: $0 measure <AP_IP>   (the AP's HaLow address, e.g. 192.168.1.235)"
ping -c 2 -W 3 "$AP_IP" >/dev/null 2>&1 || die "the AP at $AP_IP does not answer from the Alta - check the link before measuring"

say "installed modules (so the numbers below are read against a known build)"
for m in /lib/modules/$(uname -r)/updates/morse/morse.ko \
	 /lib/modules/$(uname -r)/updates/spi/spi-meson-spicc-fast.ko; do
	if [ -f "$m" ]; then
		sha256sum "$m"
		modinfo "$m" 2>/dev/null | grep -E 'vermagic|srcversion'
	else
		echo "MISSING: $m"
	fi
done
echo
echo "The pre-port morse.ko was de3e75bf18a5a42151a1b8ef2c634125975e787ffd43a23c0edd07d2e23f1349"
echo "and the pre-port controller was 5cd737ff9005fdb330f7d05f0d360455e883be99582322368f8ef5f647a48625."
echo "Both change after the rebuild, by construction - the hashes identify WHICH"
echo "build ran, not whether it was right. A missing busy-poll parameter below"
echo "would mean the new module did not load."

say "boot health gate (must be 0 in the first 60 s)"
journalctl -k -b -o short-monotonic --no-pager \
  | grep -E 'dm_read failed|reg32_write failed|reg32_read failed' \
  | sed 's/^\[ *//; s/\].*//' | awk '$1 < 60 {n++; print} END {print "count_in_first_60s=" (n+0)}'

say "failed CMD53 at fn=1 0x6050 (the interrupt base register)"
journalctl -k -b --no-pager | grep -cE 'fn=1 0x00006050|fn=1 0x6050' || true
journalctl -k -b --no-pager | grep -E 'fn=1 0x00006050|fn=1 0x6050' | head -5

say "chip-BUSY counters (new) and the read counters"
for p in spi_chip_busy_waits spi_chip_busy_polls spi_chip_busy_timeouts spi_reg_read_lost spi_reg_read_recovered; do
  printf '%s=' "$p"; cat "/sys/module/morse/parameters/$p" 2>/dev/null || echo "(absent)"
done
echo "-- are the new parameters present at all? (absent = the new module did not load) --"
for p in spi_chip_busy_poll_bytes spi_chip_busy_max_polls; do
  printf '%s=' "$p"; cat "/sys/module/morse/parameters/$p" 2>/dev/null || echo "(absent)"
done
echo "interpretation:"
echo "  waits == 0                          -> the chip never needed the wait; the busy-poll hypothesis is falsified"
echo "  waits > 0 and timeouts == 0          -> the chip needed the wait and got it; the protocol violation was real"
echo "  timeouts > 0                        -> the chip was busy beyond the ceiling; raise spi_chip_busy_max_polls or disable with spi_chip_busy_poll_bytes=0"
echo "  polls is iterations, not waits       -> divide by waits for the average poll count per waiting write"

say "chip busy timeout log lines"
journalctl -k -b --no-pager | grep -c 'Chip busy timeout after CMD53 write' || true

say "Morse SPI IRQ at idle (sampled twice, 10 s apart)"
echo "The Morse IRQ is looked up by name (its number is allocated at probe and"
echo "may change across boots). All per-CPU columns are summed because the IRQ's"
echo "affinity is 0-5; reading one column would report about 1/6 of the rate."
echo "The README's ~16,600/s figure was recorded by an unknown per-CPU or summed"
echo "method, so treat the absolute rate as indicative and compare the"
echo "idle-vs-traffic ratio, which is method-independent."
irq44() { awk '/Morse SPI IRQ/ {s=0; for (i=2; i<=NF; i++) if ($i ~ /^[0-9]+$/) s+=$i; print s+0; exit}' /proc/interrupts; }
grep 'Morse SPI IRQ' /proc/interrupts || die "no 'Morse SPI IRQ' line in /proc/interrupts - the driver did not register its IRQ"
a=$(irq44)
sleep 10
b=$(irq44)
grep 'Morse SPI IRQ' /proc/interrupts
echo "IRQ delta over 10 s = $((b - a))  => $(( (b - a) / 10 ))/s"

say "uplink TCP, Alta -> AP (30 s, 256 KiB window)"
echo "client on the Alta, server on the AP at $AP_IP; the default client->server direction IS the uplink"
# Probe the AP for whichever iperf it has and start the matching server.
AP_SRV=""
if ssh -o ConnectTimeout=8 -o BatchMode=yes root@"$AP_IP" 'command -v iperf3' >/dev/null 2>&1; then
	AP_SRV=iperf3
elif ssh -o ConnectTimeout=8 -o BatchMode=yes root@"$AP_IP" 'command -v iperf' >/dev/null 2>&1; then
	AP_SRV=iperf
else
	echo "WARNING: no iperf or iperf3 found on the AP at $AP_IP - the throughput arm cannot run."
	AP_SRV=none
fi
echo "server tool on the AP: ${AP_SRV:-none}"
a=$(irq44)
if [ "$AP_SRV" = none ]; then
	echo "skipping the upload measurement"
elif [ "$AP_SRV" = iperf3 ]; then
	if command -v iperf3 >/dev/null 2>&1; then
		ssh -o ConnectTimeout=8 -o BatchMode=yes root@"$AP_IP" 'iperf3 -s -D' >/dev/null 2>&1
		iperf3 -c "$AP_IP" -w 256K -t 30
		rc=$?
		echo "iperf3 exit: $rc"
		[ $rc -eq 0 ] || echo "WARNING: iperf3 failed (rc=$rc). A failed connection is not a throughput number."
	else
		echo "NOTE: the AP has iperf3 but the Alta does not."
		echo "      Run the client on the AP instead:  ssh root@$AP_IP 'iperf3 -c <ALTA_IP> -w 256K -t 30'"
		echo "      and paste the number here."
	fi
else
	echo "NOTE: the AP has iperf 2.1.9 only, so this number is NOT comparable to the"
	echo "      iperf3 baselines (5.67 Mbit/s). Record it separately."
	if command -v iperf >/dev/null 2>&1; then
		ssh -o ConnectTimeout=8 -o BatchMode=yes root@"$AP_IP" 'iperf -s -D -p 5001' >/dev/null 2>&1
		iperf -c "$AP_IP" -w 256K -t 30 -p 5001
		rc=$?
		echo "iperf exit: $rc"
		[ $rc -eq 0 ] || echo "WARNING: iperf failed (rc=$rc)."
	else
		echo "      The Alta has no iperf either - run the client on the AP instead."
	fi
fi
b=$(irq44)
echo "IRQ delta over the upload = $((b - a))  => $(( (b - a) / 30 ))/s"
echo "stop the AP's server when done: ssh root@$AP_IP 'pkill -f iperf'"

say "downlink TCP, AP -> Alta (run this on the AP, with the client on the AP)"
echo "from the AP:  iperf3 -c $(ip -4 -o addr show wlan0 | awk '{print $4}' | cut -d/ -f1) -w 256K -t 30"
echo "(the client sends, so this is AP -> Alta = downlink; no -R)"
echo "(run that on the AP, then paste the number here)"

say "GPIO levels: SPI_INT (gpio-567) and BUSY (gpio-570)"
cat /sys/kernel/debug/gpio | grep -E '567|570'

say "rate table and page stats"
sudo -n cat /sys/kernel/debug/ieee80211/phy1/morse/mmrc_abridged_table 2>/dev/null | head -12
sudo -n cat /sys/kernel/debug/ieee80211/phy1/morse/page_stats 2>/dev/null | head -12

say "effective module parameters"
for f in /sys/module/morse/parameters/*; do
  printf '%s=%s\n' "${f##*/}" "$(cat "$f")"
done | grep -iE 'busy|clock|retry|lifetime|txq|edge'

say "done - compare against the recorded baselines"
echo "These are the matched pre-port numbers taken on boot edadfdb4 with the"
echo "same tools (iperf3 on both ends, 256 KiB window, 40 s):"
echo "  uplink   (Alta -> AP):  3.09 Mbit/s"
echo "  downlink (AP -> Alta):  3.28 Mbit/s"
echo "  AP uplink FCS failures: 14.2 % (1789/12613)"
echo "  Morse IRQ idle:        16,837/s   (2,886/s under load)"
echo "  carried rate:          MCS3 4 MHz LGI (index 22)"
echo
echo "Read it as three separate signals, not one:"
echo "  chip-BUSY waits/polls/timeouts -> did the wait engage at all?"
echo "  AP uplink FCS fraction       -> the busy poll's own effect (it is"
echo "                                    TX-power sensitive: 0.45 % at 12 dBm"
echo "                                    vs 14.2 % at 28 dBm)"
echo "  installed .ko hashes         -> which module actually ran"
echo "The IRQ rate is NOT a success signal: the storm was measured idle-driven"
echo "(16,837/s with a quiet bus) and the backport cannot be its mechanism."
}

case "${1:-}" in
build)   part_build ;;
measure) part_measure "$@" ;;
*) echo "usage: $0 build | $0 measure <AP_IP>"; exit 2 ;;
esac
