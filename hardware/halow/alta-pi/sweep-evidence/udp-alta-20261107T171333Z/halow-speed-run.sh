#!/bin/sh
# Speed benchmark, one client at a time (never both at once): the A4 harness (TCP both
# ways 30 s each, 10 Hz ping, carrier row) and then the UDP set, for the Pi 5 and then
# the Alta. The AP's per-station byte counters bracket the TCP harness, so any traffic
# from the idle station during the other's run is visible.
set -u
cd /home/kp/thordrive/lawnberry-pi/hardware/halow/alta-pi
AP=root@192.168.1.235
SSH="ssh -o BatchMode=yes -o ConnectTimeout=6"
sta() {
	timeout 30 $SSH "$AP" "iw dev wlh0 station dump" |
		awk '/^Station/ {m = $2} /rx bytes:/ {rx[m] = $3} /tx bytes:/ {tx[m] = $3} END {for (m in tx) print m, tx[m], rx[m]}'
}
for spec in "pi5 kp@192.168.1.99 halow0 10.41.254.3 wlan0" \
	"alta ubuntu@192.168.1.65 wlan0 10.41.254.2 wlx3c330000831e"; do
	set -- $spec
	name=$1; cl=$2; hif=$3; ha=$4; wif=$5
	echo "===== $name ($cl, $hif $ha) start $(date -u +%H:%M:%SZ)"
	sta >/tmp/speed-sta-before
	CLIENT_IFACE=$hif CLIENT_HA=$ha timeout 600 sh halow-distance-sweep.sh "$AP" "$cl" 0 2>&1 |
		grep -E '^0,|^Evidence in'
	sta >/tmp/speed-sta-after
	echo "-- per-station bytes during the TCP harness:"
	awk 'NR==FNR {tx[$1]=$2; rx[$1]=$3; next}
		{printf "   station %s  AP->sta +%.2f MB  sta->AP +%.2f MB\n", $1, ($2-tx[$1])/1e6, ($3-rx[$1])/1e6}' \
		/tmp/speed-sta-before /tmp/speed-sta-after
	out=sweep-evidence/udp-$name-$(date -u +%Y%m%dT%H%M%SZ)
	CL=$cl CL_HIF=$hif CL_WIF=$wif timeout 900 sh /tmp/halow-udp-bench.sh "$out" 2>&1
	cp /tmp/halow-udp-bench.sh "$out/"
	echo "udp evidence: $out   end $(date -u +%H:%M:%SZ)"
done
rm -f /tmp/speed-sta-before /tmp/speed-sta-after
timeout 30 $SSH "$AP" 'for p in $(pidof iperf3); do kill $p; done; echo "iperf3 left on AP: [$(pidof iperf3)]"'
