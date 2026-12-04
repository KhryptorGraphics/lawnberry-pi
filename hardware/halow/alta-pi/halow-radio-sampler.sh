#!/bin/sh
# Sample the HaLow radio's state once a second, so the moment of a failure
# is on record even if nobody is watching.
#
# WHY THIS EXISTS
#
# The radio's failures are silent and their evidence is destroyed by the
# failure itself. On 2026-10-29 the link dropped twice:
#
#   13:41:54  CTRL-EVENT-BEACON-LOSS   (repeated every ~3 s)
#   13:42:22  CTRL-EVENT-DISCONNECTED reason=4 locally_generated=1
#   ...       334 s with no successful authentication
#   13:50:11  wlan0: associated
#
# The kernel journal holds none of the radio's own state, and the radio's
# counters were only readable while it was working. This writes that state
# to a file every second, so a later outage can be correlated with the
# interrupt rate, the association state and the packet counters.
#
# It needs no console and no bench trip - it runs on the board and writes
# to disk.
#
# Usage (on the Alta):
#
#   sh ~/halow-radio-sampler.sh start [interval_s] [outfile]
#   sh ~/halow-radio-sampler.sh stop
#   sh ~/halow-radio-sampler.sh status
#
# The sampler runs until stopped. It is deliberately read-only: it shells
# out to read /proc and debugfs, and touches nothing on the radio.
set -u

ACTION=${1:-status}
INTERVAL=${2:-1}
OUT=${3:-/var/log/halow-radio-sampler.log}
# The state files hold the previous sample's counters. They are written by
# the sampler loop, so they must be writable by whoever runs it - and the
# sampler may be started as root while a plain user later stops it. Put
# them next to the log rather than in /tmp, and create them up front.
STATE_DIR=${STATE_DIR:-/var/tmp}
# The state file is per-instance: two samplers sharing one would corrupt
# each other's deltas (each overwrites the other's "previous" value), and
# the resulting irq_delta would be nonsense. Key it by the output file.
STATE_KEY=$(basename "${OUT:-default}" | tr -c 'A-Za-z0-9._-' '_')
STATE=$STATE_DIR/halow-radio-sampler.$STATE_KEY.state
STATE_RX=$STATE_DIR/halow-radio-sampler.$STATE_KEY.state.rx
PIDFILE=$STATE_DIR/halow-radio-sampler.$STATE_KEY.pid
mkdir -p "$STATE_DIR" 2>/dev/null || true
# The state files are NOT truncated here. They hold the previous sample's
# counters, and after a reboot those are stale - which is exactly what the
# "counter went backwards" check detects. Truncating them here would hide
# the reboot and produce a meaningless first delta.

# Sum the Morse SPI IRQ line across every per-CPU column.
irqsum() {
	awk '/Morse SPI IRQ/ {
		s = 0
		for (i = 2; i <= NF; i++)
			if ($i ~ /^[0-9]+$/) s += $i
		print s + 0
		exit
	}' /proc/interrupts
}

# The station's association state, as the supplicant sees it.
assoc() {
	if iw dev "${IFACE:-wlan0}" link 2>/dev/null | grep -q "Connected to"; then
		echo connected
	else
		echo disconnected
	fi
}

sample() {
	now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
	irq=$(irqsum)
	rx=$(cat /sys/class/net/"${IFACE:-wlan0}"/statistics/rx_bytes 2>/dev/null || echo 0)
	tx=$(cat /sys/class/net/"${IFACE:-wlan0}"/statistics/tx_bytes 2>/dev/null || echo 0)
	# A monotonic counter is more useful than a rate for spotting a stall.
	#
	# The counters reset to zero at boot, so the first sample after a
	# reboot would compute a large NEGATIVE delta - and irq_delta is
	# exactly the column the acceptance test reads. Detect the reset and
	# report it as a first sample with the absolute values, so the line
	# that shows whether the storm survived a power cycle is readable.
	prev_irq=$(cat "$STATE" 2>/dev/null || echo 0)
	prev_rx=$(cat "$STATE_RX" 2>/dev/null || echo 0)
	echo "$irq" > "$STATE" 2>/dev/null || true
	echo "$rx" > "$STATE_RX" 2>/dev/null || true
	# A delta is only meaningful against a previous sample taken in the same
	# boot. Two cases make it meaningless, and both are worth marking:
	#   * the counter went backwards - the machine rebooted, and the stored
	#     value is from before the reset;
	#   * there is no previous sample at all - the first line of a fresh
	#     start, where the "delta" would be the whole counter.
	# The acceptance test reads irq_delta, so a nonsense number there would
	# be misread as a fault.
	if [ "$prev_irq" -eq 0 ] || [ "$irq" -lt "$prev_irq" ] || [ "$rx" -lt "$prev_rx" ]; then
		printf '%s FIRST-SAMPLE (no previous sample; counters reset at boot) irq=%s rx=%s tx=%s assoc=%s\n' \
			"$now" "$irq" "$rx" "$tx" "$(assoc)"
		return
	fi
	printf '%s irq=%s irq_delta=%s rx=%s rx_delta=%s tx=%s assoc=%s\n' \
		"$now" "$irq" "$((irq - prev_irq))" "$rx" "$((rx - prev_rx))" "$tx" "$(assoc)"
}

case "$ACTION" in
run)
	# Foreground mode, for systemd: the loop is this process, so the
	# service's lifetime is the sampler's lifetime.
	echo "sampling ${IFACE:-wlan0} every ${INTERVAL}s -> $OUT"
	while true; do
		sample >> "$OUT"
		sleep "$INTERVAL"
	done
	;;
start)
	if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
		echo "already running (pid $(cat "$PIDFILE"))"
		exit 0
	fi
	echo "sampling ${IFACE:-wlan0} every ${INTERVAL}s -> $OUT"
	(
		while true; do
			sample >> "$OUT"
			sleep "$INTERVAL"
		done
	) &
	echo $! > "$PIDFILE"
	echo "started (pid $(cat "$PIDFILE"))"
	;;
stop)
	if [ -f "$PIDFILE" ]; then
		kill "$(cat "$PIDFILE")" 2>/dev/null && echo "stopped" || echo "was not running"
		rm -f "$PIDFILE"
	else
		echo "not running"
	fi
	;;
status)
	if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
		echo "running (pid $(cat "$PIDFILE")) -> $OUT"
	else
		echo "not running"
	fi
	;;
*)
	echo "usage: $0 {start|stop|status} [interval_s] [outfile]"
	exit 1
	;;
esac
