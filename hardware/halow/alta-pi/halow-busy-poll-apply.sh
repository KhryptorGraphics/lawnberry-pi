#!/bin/sh
# Apply the chip-BUSY poll backport on the Alta and measure the result.
#
# ONE board visit, in two halves separated by a cold power cycle.
#
#   Part 1 (before the power cycle):
#       copy this repo's hardware/halow/alta-pi/morse-spi.c, morse-hw.c,
#       morse-debug.conf and spi-meson-spicc-fast.c onto the board,
#       replacing the files in /home/ubuntu/halow/alta-pi/, then:
#       sudo sh ~/halow-busy-poll-apply.sh build
#
#   ... power-cycle the board ...
#
#   Part 2 (after the power cycle):
#       sudo sh ~/halow-busy-poll-apply.sh measure <AP_IP>
#
# Part 1 refuses to build unless the board's morse-spi.c and morse-hw.c are
# byte-identical to the patched files in this repository, because install.sh
# copies those files over the Morse tree's spi.c and hw.c before the build. A
# wrong or unpatched file therefore fails loudly instead of silently
# installing an unpatched module.
#
# morse-hw.c carries upstream mm6108-2.2.2's spurious-interrupt guard: the
# INT1_STS read's return value is checked, so a failed read no longer leaves
# a level-triggered SPI_INT re-firing forever. That loop is the leading
# cause of the radio wedge. See README.md, "THE RADIO WEDGE".
set -u

TREE=/home/ubuntu/halow/morse-0.20260728-mm6108
REPO=/home/ubuntu/halow/alta-pi

# sha256 of hardware/halow/alta-pi/morse-spi.c in this repository.
EXPECT_SHA=63bb87d85a6dfa6466ed12df5a10aea11f46ec6ebd7286b2302bf37a7f75cfed
# sha256 of hardware/halow/alta-pi/morse-debug.conf in this repository.
EXPECT_CONF=b7aa3e1415573dd7aa5b18c47c010f28cd85c10eed4b2a02572f9ee8aa6bc136
# sha256 of hardware/halow/alta-pi/spi-meson-spicc-fast.c in this repository.
# install.sh builds this module too, so an unverified copy would silently
# build the controller driver without the DMA-tail fix.
EXPECT_SPICC=55d0debd94f25200c31aac19892b3f194a6184eb8584c7062d9f3187389149e1
# sha256 of hardware/halow/alta-pi/morse-hw.c in this repository.
# install.sh copies this over the tree's hw.c, so an unverified copy would
# silently build a morse.ko WITHOUT the spurious-interrupt guard - the
# leading cause of the radio wedge.
EXPECT_HW=043c5dabb022f17b125e5362f188fc942908284aa9450c958bd389ae4462841f

say() { printf '\n===== %s =====\n' "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

part_build() {
say "1. pre-flight"
[ -d "$TREE" ] || die "Morse tree $TREE missing"
[ -f "$REPO/morse-spi.c" ] || die "$REPO/morse-spi.c missing"
[ -f "$REPO/morse-hw.c" ] || die "$REPO/morse-hw.c missing"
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
goth=$(sha256sum "$REPO/morse-hw.c" | awk '{print $1}')
echo "morse-hw.c       expected $EXPECT_HW"
echo "morse-hw.c       on board  $goth"
[ "$goth" = "$EXPECT_HW" ] || die "morse-hw.c does not match the patched file. Copy hardware/halow/alta-pi/morse-hw.c from the repository onto the board (replacing $REPO/morse-hw.c) and re-run."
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
# The spurious-interrupt guard must actually be in the hw.c that will be
# built. Without it the level-triggered SPI_INT re-fires forever and the
# wedge comes back.
#
# The marker is the distinctive comment line, NOT "if (ret)" - that string
# occurs at many unrelated sites in the driver and would match a file
# without the guard.
grep -q 'Check the return value of the INT1_STS read' "$REPO/morse-hw.c" \
  || die "morse-hw.c has no INT1_STS read guard"
grep -q 'MORSE_REG_INT1_STS' "$REPO/morse-hw.c" \
  || die "morse-hw.c does not touch the INT1_STS register"
# The tree's own hw.c must be the pristine upstream 2.0.1 file, so that
# replacing it with morse-hw.c is a single known change rather than a
# rebase onto something already modified. If it has been patched before,
# the difference between the tree and morse-hw.c is no longer just the
# guard.
EXPECT_TREE_HW=0106ff6c1974fd6bceaa4df55d1a85f8ea796e2f752f88154d7458b0ba5fcde7
gottree=$(sha256sum "$TREE/hw.c" 2>/dev/null | awk '{print $1}')
echo "tree hw.c     expected $EXPECT_TREE_HW"
echo "tree hw.c     on board  ${gottree:-MISSING}"
if [ "${gottree:-}" != "$EXPECT_TREE_HW" ]; then
	if grep -q 'Check the return value of the INT1_STS read' "$TREE/hw.c" 2>/dev/null; then
		echo "NOTE: the tree's hw.c already carries the guard (a previous run)."
	else
		die "the tree's hw.c is not the pristine upstream 2.0.1 file - replacing it with morse-hw.c would no longer be a single known change. Inspect $TREE/hw.c before continuing."
	fi
fi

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
# install.sh copies $REPO/morse-hw.c over $TREE/hw.c before the build.
grep -q 'Check the return value of the INT1_STS read' "$TREE/hw.c" \
  || die "$TREE/hw.c has no INT1_STS read guard after install.sh - the built module still has the spurious-interrupt loop"
echo "built hw.c:  $(sha256sum "$TREE/hw.c")"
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
# NOTE: the AP reachability check is a WARNING, not a gate, and it runs AFTER
# the state dump below. On a boot where the radio comes up wedged - this
# board's history - an early 'die' would discard the chip-BUSY counters,
# which are the whole point of the visit.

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
echo "-- RUNNING module, not the one on disk --"
run_src=$(cat /sys/module/morse/srcversion 2>/dev/null)
inst_src=$(modinfo -F srcversion /lib/modules/$(uname -r)/updates/morse/morse.ko 2>/dev/null)
echo "running   morse srcversion: ${run_src:-(unknown)}"
echo "installed morse srcversion: ${inst_src:-(unknown)}"
if [ -z "$run_src" ] || [ -z "$inst_src" ]; then
	echo "UNKNOWN: could not read one of the two values (the module may not be"
	echo "         loaded yet, or the .ko is absent). Do NOT discard this boot on"
	echo "         that basis - decide from whether the spi_chip_busy_* parameters"
	echo "         exist below."
elif [ "$run_src" = "$inst_src" ]; then
	echo "MATCH: the installed build is the one running."
else
	echo "MISMATCH: the running module is NOT the installed build."
	echo "         The busy-poll counters below do not exist on the running"
	echo "         module, and nothing below is a measurement of the backport."
fi
echo "the busy-poll build is srcversion 44F8DA607456487060B8478"
echo "the pre-port build is  srcversion F6FAF26BBF4C459B89618F7"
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
_poll_bytes_here=$(cat /sys/module/morse/parameters/spi_chip_busy_poll_bytes 2>/dev/null)
if [ -z "$_poll_bytes_here" ]; then
	echo "  UNKNOWN - spi_chip_busy_poll_bytes could not be read, so whether the"
	echo "  poll was even enabled is unknown. The counters below cannot be"
	echo "  interpreted until that is settled."
elif [ "$_poll_bytes_here" -eq 0 ] 2>/dev/null; then
	echo "  *** THE POLL IS DISABLED (spi_chip_busy_poll_bytes=0). ***"
	echo "  *** The wait code never runs, so waits == 0 BY CONSTRUCTION. This is"
	echo "  *** the CONTROL arm of the A/B - the pre-port behaviour being"
	echo "  *** measured. It is NOT a falsification of the busy-poll hypothesis"
	echo "  *** and says nothing about the chip. Read the throughput numbers"
	echo "  *** and the IRQ rate instead."
else
	echo "  waits == 0                          -> the chip never needed the wait; the busy-poll hypothesis is falsified"
	echo "  waits > 0 and timeouts == 0          -> the chip needed the wait and got it; the protocol violation was real"
	echo "  timeouts > 0                        -> the chip was busy beyond the ceiling; raise spi_chip_busy_max_polls or disable with spi_chip_busy_poll_bytes=0"
	echo "  polls is iterations, not waits       -> divide by waits for the average poll count per waiting write"
fi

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

say "warm-up (so the measurement is not taken on a cold rate controller)"
echo "The pre-port baseline was taken on a board that had been up ~27 min and had"
echo "already carried traffic (its rate table showed MCS3 carried, 10,330 attempts)."
echo "A fresh boot carried MCS2 with only 18 packets sent, so a working fix could"
echo "read as a regression if measured cold. This pushes traffic first."
WARM=${WARM:-120}
echo "warming up for ${WARM} s (set WARM=0 to skip)"
if [ "$WARM" -gt 0 ] && command -v iperf3 >/dev/null 2>&1; then
	iperf3 -c "$AP_IP" -p "${AP_PORT:-5201}" -w 256K -t "$WARM" >/dev/null 2>&1 \
	  && echo "warm-up done" || echo "WARNING: the warm-up transfer failed - the AP server may not be running"
fi
echo "carried rate now (compare with the baseline's MCS3 index 22):"
# head -6 stops after the header rows and shows no rate line at all; the
# abridged table needs a deeper slice to include the rate rows.
sudo -n cat /sys/kernel/debug/ieee80211/phy1/morse/mmrc_abridged_table 2>/dev/null | head -12

say "AP reachability (a warning, not a gate - the state above is what matters)"
if ping -c 2 -W 3 "$AP_IP" >/dev/null 2>&1; then
	echo "the AP at $AP_IP answers from the Alta"
else
	echo "WARNING: the AP at $AP_IP does NOT answer from the Alta."
	echo "         The radio may be up but not associated, or the link is down."
	echo "         The counter and state dump above is still valid and is the"
	echo "         reason to keep this boot. The throughput arms cannot run."
fi

say "uplink TCP, Alta -> AP (40 s, 256 KiB window)"
echo "client on the Alta, server on the AP at $AP_IP; the default client->server direction IS the uplink"
echo "The AP's iperf3 server must already be running there."
echo "  From a host that can reach the AP:  ssh root@$AP_IP 'iperf3 -s -D -p ${AP_PORT:-5201}'"
echo "  (the Alta has no SSH key for the AP, so the server cannot be started from here)"
echo "40 s matches the pre-port baseline window exactly - a shorter window absorbs"
echo "more slow-start and understates the rate against the 3.09 Mbit/s baseline."
AP_PORT=${AP_PORT:-5201}
echo "-- is the AP's iperf3 server actually listening on $AP_PORT? --"
if ping -c 1 -W 2 "$AP_IP" >/dev/null 2>&1; then
	echo "the AP answers; check the server from the AP itself:"
	echo "  ssh root@$AP_IP 'pgrep -af iperf3; netstat -ltn | grep $AP_PORT'"
	echo "  # and if it is not listening:"
	echo "  ssh root@$AP_IP 'iperf3 -s -D -p $AP_PORT'"
else
	echo "WARNING: the AP does not answer, so the upload cannot run at all."
fi
busy_counters() {
  for p in spi_chip_busy_waits spi_chip_busy_polls spi_chip_busy_timeouts; do
    # An ABSENT parameter must never read as 0. Mapping absence to 0 would let
    # a build without the busy-poll counters print "delta = 0" for all three,
    # which the interpretation would then read as "the wait never engaged" -
    # a false conclusion manufactured by a module that was never loaded.
    v=$(cat "/sys/module/morse/parameters/$p" 2>/dev/null)
    [ -n "$v" ] || v="(absent)"
    printf '%s=%s\n' "$p" "$v"
  done
}
busy_before=$(busy_counters)
a=$(irq44)
if command -v iperf3 >/dev/null 2>&1; then
	iperf3 -c "$AP_IP" -p "$AP_PORT" -w 256K -t 40
	rc=$?
	echo "iperf3 exit: $rc"
	[ $rc -eq 0 ] || echo "WARNING: iperf3 failed (rc=$rc). If the server is not running on the AP at $AP_IP:$AP_PORT, this is not a throughput number."
else
	echo "NOTE: iperf3 is not installed on the Alta; using iperf 2.1.9."
	echo "      That number is NOT comparable to the iperf3 baseline - record it separately."
	if command -v iperf >/dev/null 2>&1; then
		iperf -c "$AP_IP" -p "$AP_PORT" -w 256K -t 40
		rc=$?
		echo "iperf exit: $rc"
		[ $rc -eq 0 ] || echo "WARNING: iperf failed (rc=$rc)."
	else
		echo "      The Alta has no iperf either - run the client on the AP instead."
	fi
fi
b=$(irq44)
busy_after=$(busy_counters)
echo "IRQ delta over the upload = $((b - a))  => $(( (b - a) / 40 ))/s"
echo
echo "chip-BUSY counters, absolute and DELTA over the 40 s upload:"
echo "before: $busy_before"
echo "after:  $busy_after"
busy_counters_present=yes
# Is the poll even enabled? If spi_chip_busy_poll_bytes is 0 the wait code
# never runs, so spi_chip_busy_waits is 0 BY CONSTRUCTION - that is the
# control arm of the A/B, not a falsification of the hypothesis.
poll_bytes=$(cat /sys/module/morse/parameters/spi_chip_busy_poll_bytes 2>/dev/null)
if [ -z "$poll_bytes" ]; then
	echo "poll state: UNKNOWN (spi_chip_busy_poll_bytes unreadable)"
elif [ "$poll_bytes" -eq 0 ] 2>/dev/null; then
	echo "poll state: DISABLED (spi_chip_busy_poll_bytes=0)"
	echo "  *** THIS IS THE CONTROL ARM. The wait code never runs, so"
	echo "  *** spi_chip_busy_waits is 0 BY CONSTRUCTION. That is the point"
	echo "  *** of this arm, and it is NOT a falsification of the busy-poll"
	echo "  *** hypothesis - it is the pre-port behaviour being measured."
	busy_counters_present=control
else
	echo "poll state: ENABLED (spi_chip_busy_poll_bytes=$poll_bytes)"
fi
for p in spi_chip_busy_waits spi_chip_busy_polls spi_chip_busy_timeouts; do
  bv=$(echo "$busy_before" | grep "^$p=" | cut -d= -f2)
  av=$(echo "$busy_after"  | grep "^$p=" | cut -d= -f2)
  case "$bv$av" in
    *"(absent)"*)
      echo "  delta $p = UNAVAILABLE (counter absent - the new module is not loaded)"
      busy_counters_present=no
      ;;
    *)
      echo "  delta $p = $((av - bv))"
      ;;
  esac
done
if [ "$busy_counters_present" = no ]; then
  echo
  echo "*** The chip-BUSY counters DO NOT EXIST on this build. ***"
  echo "*** Any 'waits == 0' reading is an ARTEFACT of the module not being"
  echo "*** loaded, NOT a measurement. The busy-poll hypothesis is NOT"
  echo "*** falsified by this boot. Check /sys/module/morse/srcversion above."
fi
echo "The DELTA is the load-test signal. The absolute values also include the"
echo "CMD53 writes of the firmware upload at boot, so a nonzero absolute 'waits'"
echo "cannot be attributed to the 40 s transfer - the same shared-counter"
echo "ambiguity the README records for spi_reg_read_*."

say "downlink TCP, AP -> Alta"
# The Alta runs the SERVER and the AP runs the CLIENT: the client sends, so
# AP -> Alta is the downlink. The Alta can start its own server; it cannot
# ssh to the AP (no key), so the client command must be run on the AP.
ALTA_IP4=$(ip -4 -o addr show wlan0 2>/dev/null | awk '{print $4}' | cut -d/ -f1)
[ -n "$ALTA_IP4" ] || ALTA_IP4=$(hostname -I 2>/dev/null | awk '{print $1}')
if command -v iperf3 >/dev/null 2>&1; then
	iperf3 -s -D -p 5201 >/dev/null 2>&1
	echo "iperf3 server started on the Alta at ${ALTA_IP4:-<its-IP>}:5201"
	echo "now run this ON THE AP:"
	echo "  iperf3 -c ${ALTA_IP4:-<ALTA_IP>} -p 5201 -w 256K -t 40"
	echo "(the client sends, so this is AP -> Alta = downlink; no -R)"
	echo "the 40 s duration matches the pre-port baseline exactly"
else
	echo "NOTE: iperf3 is not on the Alta. Run iperf3 on the AP against the"
	echo "      Alta with the client on the AP instead:"
	echo "  iperf3 -c ${ALTA_IP4:-<ALTA_IP>} -p 5201 -w 256K -t 40"
fi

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
echo "  Morse IRQ idle:        ~17,400/s   (1,100-9,000/s under load)"
echo "  carried rate:          MCS3 4 MHz LGI (index 22)"
echo
echo "Read it as three separate signals, not one:"
echo "  chip-BUSY waits/polls/timeouts -> did the wait engage at all?"
echo "                                    Compare the DELTA over the upload,"
echo "                                    not the absolute value (the absolute"
echo "                                    also counts the boot-time firmware"
echo "                                    upload's CMD53 writes)."
echo "                                    ONLY if the counters EXIST and the"
echo "                                    poll was ENABLED. If the delta block"
echo "                                    above said UNAVAILABLE, the module did"
echo "                                    not load and NOTHING here is a"
echo "                                    measurement. If the poll was DISABLED"
echo "                                    (poll_bytes=0), waits is 0 by"
echo "                                    construction - that is the CONTROL"
echo "                                    arm, not a falsification."
echo "  AP-side link counters          -> the RF/link health. Run ON THE AP:"
echo "      iw dev wlh0 station dump | grep -E 'tx retries|tx failed|signal'"
echo "      cat /sys/class/net/wlh0/statistics/rx_crc_errors"
echo "      cat /sys/class/net/wlh0/statistics/rx_errors"
echo "  installed .ko hashes           -> which module actually ran"
echo
echo "The IRQ rate is NOT a success signal: the storm is a continuous"
echo "spurious-interrupt loop (~17,400/s idle, ~4,000/s under load, ~1.00"
echo "driver read per interrupt in both states). By MECHANISM the backport"
echo "cannot touch it: the backport changes the CMD53 WRITE path, while the"
echo "storm is spurious-interrupt register READS on a different path."
echo
echo "NOTE on the AP-side FCS fraction: the historical 14.2 % (1789/12613) came"
echo "from counters named 'RX MPDUs with FCS fail' and 'RX signal field"
echo "error'. Those names do NOT exist in the current AP or Alta driver builds,"
echo "and no command that reads them is recorded in this repository. That arm"
echo "is therefore NOT available on this pair - do not report an FCS"
echo "percentage for this boot. The README documents what was searched."
}

case "${1:-}" in
build)   part_build ;;
measure) part_measure "$@" ;;
*) echo "usage: $0 build | $0 measure <AP_IP>"; exit 2 ;;
esac
